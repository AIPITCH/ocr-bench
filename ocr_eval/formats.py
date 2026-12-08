"""Output formats.

Every prompt of ``prompts.yml`` produces a specific kind of answer (plain text,
JSON text lines with boxes, fact lines, JSON facts...). An *output format*
knows, for one kind of answer:

* how to parse a **model response** stored in a run report,
* how to parse / validate a **ground-truth entry** written by a human,
* how to render both into the same canonical **text view** that text metrics
  compare (structured ``data`` is kept too, for future structure-aware metrics
  such as bbox IoU or fact-level F1).

Adding a format = subclass ``OutputFormat`` and decorate it with
``@register_format``. Prompts are bound to formats in ``groundtruth.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .textutil import coerce_json, response_to_text


@dataclass
class Parsed:
    """A model response or a ground-truth reference, ready to be scored."""
    text: str                       # canonical text view (what text metrics see)
    data: Any = None                # structured content (items, facts, ...)
    format: str = "text"
    format_ok: bool = True          # the answer follows the format the prompt asked for
    notes: list[str] = field(default_factory=list)


FORMATS: dict[str, "OutputFormat"] = {}


def register_format(cls):
    inst = cls()
    FORMATS[inst.name] = inst
    return cls


def get_format(name: str) -> "OutputFormat":
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError("Unknown output format '{}' (known: {})".format(name, ", ".join(sorted(FORMATS))))


class OutputFormat:
    name: str = ""
    description: str = ""
    #: keys a ground-truth entry may use besides the common ones
    reference_keys: tuple[str, ...] = ()

    # -- model side -----------------------------------------------------
    def parse_response(self, response: Any) -> Parsed:
        raise NotImplementedError

    # -- ground-truth side ------------------------------------------------
    def parse_reference(self, entry: dict, load_text: Callable[[dict, str], str | None]) -> Parsed:
        raise NotImplementedError

    def validate_reference(self, entry: dict) -> list[str]:
        return []

    def skeleton(self, draft: Parsed | None) -> dict:
        """Ground-truth entry template, optionally pre-filled from a model answer."""
        return {"text": draft.text if draft else ""}


# ---------------------------------------------------------------------------
@register_format
class TextFormat(OutputFormat):
    name = "text"
    description = "Free text (OCR transcription, description...). Reference: text or text_file."
    reference_keys = ("text", "text_file")

    def parse_response(self, response):
        return Parsed(text=response_to_text(response), data=None, format=self.name)

    def parse_reference(self, entry, load_text):
        return Parsed(text=load_text(entry, "text") or "", format=self.name)

    def validate_reference(self, entry):
        if "text" not in entry and "text_file" not in entry:
            return ["needs 'text' or 'text_file'"]
        if "text" in entry and not isinstance(entry["text"], str):
            return ["'text' must be a string"]
        return []


# ---------------------------------------------------------------------------
def _items_text(items: list) -> str:
    return "\n".join(str(i.get("text", "")) for i in items if isinstance(i, dict))


def _bbox_error(bbox) -> str | None:
    if bbox is None:
        return None
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
        return "must be [x_min, y_min, x_max, y_max]"
    if not (0 <= bbox[0] < bbox[2] <= 999 and 0 <= bbox[1] < bbox[3] <= 999):
        return "must satisfy 0 <= min < max <= 999"
    return None


@register_format
class BBoxItemsFormat(OutputFormat):
    name = "bbox_items"
    description = ('JSON {"items": [{"text", "bbox", "polygon", "confidence"}]} as asked by json-bboxes. '
                   "Reference: items (text + optional bbox/polygon) or text/text_file.")
    reference_keys = ("items", "text", "text_file")

    def parse_response(self, response):
        obj, ok = coerce_json(response)
        items = obj.get("items") if isinstance(obj, dict) else None
        if ok and isinstance(items, list):
            notes = []
            bad = sum(1 for i in items if not isinstance(i, dict) or "text" not in i)
            if bad:
                notes.append("{} item(s) without text".format(bad))
            return Parsed(text=_items_text(items), data=items, format=self.name,
                          format_ok=bad == 0, notes=notes)
        return Parsed(text=response_to_text(response), data=None, format=self.name, format_ok=False,
                      notes=["no valid {\"items\": [...]} JSON found; raw answer used as text"])

    def parse_reference(self, entry, load_text):
        if "items" in entry:
            items = [i if isinstance(i, dict) else {"text": str(i)} for i in entry["items"]]
            return Parsed(text=_items_text(items), data=items, format=self.name)
        return Parsed(text=load_text(entry, "text") or "", data=None, format=self.name)

    def validate_reference(self, entry):
        errs = []
        if not any(k in entry for k in ("items", "text", "text_file")):
            return ["needs 'items', 'text' or 'text_file'"]
        for n, item in enumerate(entry.get("items") or []):
            if isinstance(item, str):
                continue
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                errs.append("items[{}] needs a 'text' string".format(n))
                continue
            err = _bbox_error(item.get("bbox"))
            if err:
                errs.append("items[{}].bbox {}".format(n, err))
        return errs

    def skeleton(self, draft):
        if draft and draft.data:
            # model answers may hold invalid boxes or non-string texts: keep a valid reference
            return {"items": [{"text": str(i.get("text", "")),
                               **{k: i[k] for k in ("bbox", "polygon")
                                  if i.get(k) is not None and not (k == "bbox" and _bbox_error(i[k]))}}
                              for i in draft.data if isinstance(i, dict)]}
        return {"items": [{"text": draft.text if draft else "", "bbox": [0, 0, 999, 999]}]}


# ---------------------------------------------------------------------------
# re.S: a fact_json value may hold line breaks; init-gt then writes the fact line as a YAML block (|-)
FACT_LINE_RE = re.compile(r"^\s*\[([A-Za-z_]+)\]\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*$", re.S)
_SUFFIX_RE = re.compile(r"\s*\((estimated|uncertain)\)\s*$", re.I)
FACT_CATEGORIES = ("type", "object", "count", "position", "action", "setting", "text",
                   "watermark", "data", "ui", "style", "limitation")


def fact_from_line(line: str) -> dict | None:
    m = FACT_LINE_RE.match(line)
    if not m:
        return None
    category, subject, attribute, value = m.groups()
    certainty = "observed"
    s = _SUFFIX_RE.search(value)
    if s:
        certainty, value = s.group(1).lower(), value[:s.start()]
    return {"category": category.lower(), "subject": subject, "attribute": attribute,
            "value": value, "certainty": certainty}


def fact_to_line(f: dict) -> str:
    """Canonical rendering shared by image-facts and image-facts-json, so both compare alike.

    image-facts quotes text values ("Rue de la Gare") while image-facts-json does not:
    surrounding double quotes are dropped.
    """
    value = str(f.get("value", ""))
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    line = "[{}] {} | {} | {}".format(str(f.get("category", "")).upper(), f.get("subject", ""),
                                      f.get("attribute", ""), value)
    cert = str(f.get("certainty", "observed")).lower()
    if cert in ("estimated", "uncertain"):
        line += " ({})".format(cert)
    return line


def _reference_facts(entry: dict) -> list[dict]:
    facts = []
    for f in entry.get("facts") or []:
        if isinstance(f, str):
            parsed = fact_from_line(f)
            facts.append(parsed if parsed else {"category": "", "subject": "", "attribute": "", "value": f})
        elif isinstance(f, dict):
            facts.append({"certainty": "observed", **f})
    return facts


def _validate_facts(entry: dict) -> list[str]:
    if "facts" not in entry and "text" not in entry and "text_file" not in entry:
        return ["needs 'facts' (or 'text' / 'text_file')"]
    errs = []
    for n, f in enumerate(entry.get("facts") or []):
        if isinstance(f, str):
            if not fact_from_line(f):
                errs.append('facts[{}] is not "[CATEGORY] subject | attribute | value"'.format(n))
            continue
        if not isinstance(f, dict):
            errs.append("facts[{}] must be a string or a mapping".format(n))
            continue
        missing = [k for k in ("category", "subject", "attribute", "value") if k not in f]
        if missing:
            errs.append("facts[{}] misses {}".format(n, ", ".join(missing)))
        if str(f.get("category", "")).lower() not in FACT_CATEGORIES:
            errs.append("facts[{}].category '{}' not in {}".format(n, f.get("category"), ", ".join(FACT_CATEGORIES)))
        if f.get("certainty", "observed") not in ("observed", "estimated", "uncertain"):
            errs.append("facts[{}].certainty must be observed, estimated or uncertain".format(n))
    return errs


class _FactsBase(OutputFormat):
    reference_keys = ("facts", "text", "text_file")

    def parse_reference(self, entry, load_text):
        if "facts" in entry:
            facts = _reference_facts(entry)
            return Parsed(text="\n".join(fact_to_line(f) for f in facts), data=facts, format=self.name)
        return Parsed(text=load_text(entry, "text") or "", format=self.name)

    def validate_reference(self, entry):
        return _validate_facts(entry)

    def skeleton(self, draft):
        if draft and draft.data:
            return {"facts": [fact_to_line(f) for f in draft.data]}
        return {"facts": ["[TYPE] image | kind | photograph"]}


@register_format
class FactLinesFormat(_FactsBase):
    name = "fact_lines"
    description = 'One "[CATEGORY] subject | attribute | value" fact per line (image-facts).'

    def parse_response(self, response):
        raw = response_to_text(response)
        lines = [l for l in raw.splitlines() if l.strip()]
        facts, bad = [], 0
        for line in lines:
            f = fact_from_line(line)
            if f:
                facts.append(f)
            else:
                bad += 1
        if not facts:
            return Parsed(text=raw, data=None, format=self.name, format_ok=False,
                          notes=["no fact line found; raw answer used as text"])
        notes = ["{} non-fact line(s) ignored".format(bad)] if bad else []
        return Parsed(text="\n".join(fact_to_line(f) for f in facts), data=facts, format=self.name,
                      format_ok=bad == 0, notes=notes)


@register_format
class FactJsonFormat(_FactsBase):
    name = "fact_json"
    description = 'JSON {"facts": [{"category", "subject", "attribute", "value", "certainty"}]} (image-facts-json).'

    def parse_response(self, response):
        obj, ok = coerce_json(response)
        facts = obj.get("facts") if isinstance(obj, dict) else None
        if ok and isinstance(facts, list):
            good = [f for f in facts if isinstance(f, dict)]
            return Parsed(text="\n".join(fact_to_line(f) for f in good), data=good, format=self.name,
                          format_ok=len(good) == len(facts),
                          notes=[] if len(good) == len(facts) else ["non-object facts ignored"])
        return Parsed(text=response_to_text(response), data=None, format=self.name, format_ok=False,
                      notes=["no valid {\"facts\": [...]} JSON found; raw answer used as text"])
