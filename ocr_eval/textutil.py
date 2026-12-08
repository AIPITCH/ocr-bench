"""Small text helpers shared by formats, metrics and the engine."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, fields
from typing import Any

_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n?```\s*$", re.S)


def strip_code_fence(text: str) -> str:
    """Remove ONE Markdown code fence wrapping the whole text (```json ... ```)."""
    m = _FENCE_RE.match(text)
    return m.group(1) if m else text


def coerce_json(value: Any) -> tuple[Any, bool]:
    """Return (object, ok).

    run.py stores ``json.loads(response)`` when it succeeds, otherwise the raw
    string. Models often wrap JSON in Markdown fences or add a sentence around
    it, so strings get a second, more lenient chance here.
    """
    if not isinstance(value, str):
        return value, True
    text = strip_code_fence(value.strip())
    try:
        return json.loads(text), True
    except (ValueError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start:end + 1]), True
        except ValueError:
            pass
    return value, False


def response_to_text(value: Any) -> str:
    """Best-effort plain text of a raw model response (str, dict, list, number...)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("items"), list):
        # same convention as extract_text.py
        return "".join(str(i.get("text", "")) + "\n" for i in value["items"] if isinstance(i, dict))
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=1)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@dataclass
class Normalization:
    """Text normalisation applied to BOTH candidate and reference before metrics."""
    unicode: str | None = "NFC"       # NFC, NFKC, NFD, NFKD or None
    strip: bool = True                # trim leading / trailing whitespace
    strip_code_fences: bool = True    # drop a Markdown fence wrapping the whole text
    collapse_whitespace: bool = False # runs of spaces/tabs -> one space, keep line breaks
    collapse_newlines: bool = False   # runs of blank lines -> one line break
    lowercase: bool = False

    @classmethod
    def from_dict(cls, d: dict | None) -> "Normalization":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError("Unknown normalization option(s): {}".format(", ".join(sorted(unknown))))
        return cls(**d)

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def __call__(self, text: str) -> str:
        if text is None:
            return ""
        if self.unicode:
            text = unicodedata.normalize(self.unicode, text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.strip_code_fences:
            text = strip_code_fence(text)
        if self.collapse_whitespace:
            text = re.sub(r"[ \t\u00a0]+", " ", text)
            text = re.sub(r" *\n *", "\n", text)
        if self.collapse_newlines:
            text = re.sub(r"\n{2,}", "\n", text)
        if self.lowercase:
            text = text.lower()
        if self.strip:
            text = text.strip()
        return text
