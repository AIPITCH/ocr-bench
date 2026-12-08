"""Turn OpenAI-style message content parts into InputDoc objects.

Supported parts (in the last user message that contains files):
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  {"type": "image_url", "image_url": {"url": "https://..."}}
  {"type": "image_url", "image_url": {"url": "file:///abs/path.png"}}   (opt-in)
  {"type": "file", "file": {"file_data": "data:application/pdf;base64,...", "filename": "a.pdf"}}
  {"type": "input_image", "image_url": "..."}                            (Responses-style)
  {"type": "text", "text": "..."}  -> becomes the prompt
"""

from __future__ import annotations

import base64
import binascii
import mimetypes
import os
import urllib.parse
import urllib.request
from typing import Any

from .backend import InputDoc

MAX_BYTES = int(os.environ.get("OCRSERVE_MAX_BYTES", 64 * 1024 * 1024))
ALLOW_LOCAL = os.environ.get("OCRSERVE_ALLOW_LOCAL_FILES", "0") == "1"
ALLOW_REMOTE = os.environ.get("OCRSERVE_ALLOW_REMOTE_URLS", "1") == "1"


class InputError(ValueError):
    pass


def sniff_mime(data: bytes, hint: str | None = None) -> str:
    if data[:5] == b"%PDF-":
        return "application/pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"BM":
        return "image/bmp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if hint and hint != "application/octet-stream":
        return hint
    return "image/png"


def _decode_data_url(url: str) -> tuple[bytes, str | None]:
    header, _, payload = url.partition(",")
    mime = header[5:].split(";", 1)[0] or None
    try:
        if ";base64" in header:
            return base64.b64decode(payload, validate=False), mime
        return urllib.parse.unquote_to_bytes(payload), mime
    except (binascii.Error, ValueError) as e:
        raise InputError(f"invalid data URL: {e}") from e


def load_url(url: str, filename: str | None = None) -> InputDoc:
    url = url.strip()
    if url.startswith("data:"):
        data, mime = _decode_data_url(url)
        name = filename or "upload"
    elif url.startswith(("http://", "https://")):
        if not ALLOW_REMOTE:
            raise InputError("remote URLs are disabled (OCRSERVE_ALLOW_REMOTE_URLS=0)")
        req = urllib.request.Request(url, headers={"User-Agent": "ocrserve/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read(MAX_BYTES + 1)
            mime = r.headers.get_content_type()
        name = filename or os.path.basename(urllib.parse.urlparse(url).path) or "remote"
    elif url.startswith("file://") or os.path.isabs(url):
        if not ALLOW_LOCAL:
            raise InputError("local files are disabled (set OCRSERVE_ALLOW_LOCAL_FILES=1)")
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path) if url.startswith("file://") else url
        with open(path, "rb") as f:
            data = f.read(MAX_BYTES + 1)
        mime = mimetypes.guess_type(path)[0]
        name = filename or os.path.basename(path)
    else:
        # Some clients send raw base64 without a data: prefix.
        try:
            data, mime, name = base64.b64decode(url, validate=True), None, filename or "upload"
        except (binascii.Error, ValueError) as e:
            raise InputError("unsupported image/file reference") from e
    if len(data) > MAX_BYTES:
        raise InputError(f"file larger than {MAX_BYTES} bytes")
    return InputDoc(data=data, mime=sniff_mime(data, mime), filename=name)


def _url_of(part: dict[str, Any]) -> str | None:
    v = part.get("image_url")
    if isinstance(v, dict):
        return v.get("url")
    return v


def parse_messages(messages: list[dict[str, Any]]) -> tuple[list[InputDoc], str | None]:
    """Use the LAST user message that carries files (chat UIs resend history)."""
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            continue
        docs: list[InputDoc] = []
        texts: list[str] = []
        for part in content or []:
            t = part.get("type")
            if t in ("image_url", "input_image"):
                url = _url_of(part)
                if url:
                    docs.append(load_url(url))
            elif t in ("file", "input_file"):
                f = part.get("file", part)
                data = f.get("file_data") or f.get("data")
                if not data:
                    raise InputError("file part without file_data (file_id is not supported)")
                if not data.startswith("data:"):
                    data = "data:application/octet-stream;base64," + data
                docs.append(load_url(data, filename=f.get("filename")))
            elif t in ("text", "input_text"):
                texts.append(part.get("text", ""))
        if docs:
            prompt = "\n".join(s for s in texts if s.strip()) or None
            return docs, prompt
    raise InputError("no image or file found in the user messages")
