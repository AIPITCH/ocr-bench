"""Call any OCR model behind llama-swap with the standard OpenAI SDK.

    pip install openai
    python scripts/client_example.py indra-ocr samples/page.png
    python scripts/client_example.py teleocr:photo photo.jpg
    python scripts/client_example.py teleocr report.pdf
"""

import base64
import mimetypes
import sys

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")


def part(path: str) -> dict:
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    if mime == "application/pdf":
        return {"type": "file", "file": {"filename": path, "file_data": f"data:{mime};base64,{b64}"}}
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def ocr(model: str, *paths: str, **ocr_options) -> tuple[str, list]:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [part(p) for p in paths]}],
        extra_body={"ocr_options": ocr_options} if ocr_options else None,
    )
    pages = (resp.model_extra or {}).get("ocr", {}).get("pages", [])
    return resp.choices[0].message.content, pages


if __name__ == "__main__":
    model, *files = sys.argv[1:]
    text, pages = ocr(model, *files)
    print(text)
    print(f"\n[{len(pages)} page(s)]", file=sys.stderr)
