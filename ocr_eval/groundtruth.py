"""Ground-truth format, loading and validation.

See GROUND_TRUTH.md for the full specification. In short, a ground-truth file
is YAML (or JSON) and is keyed by image file name, then by prompt name::

    schema_version: 1
    prompt_specs:                     # optional: bind prompts to output formats
      plain-text-ocr:
        format: text
        prompt_sha256: 3f1c...        # optional: sha256 of the prompt text
    images:
      - file: invoice.png
        sha256: 9ab2...               # optional: sha256 of the image (= report filehash)
        prompts:
          plain-text-ocr:
            text: |
              INVOICE No 42
          empty:
            same_as: plain-text-ocr   # reuse another prompt's reference
          image-description:          # several acceptable references: best one counts
            - text: A scanned invoice ...
            - text_file: refs/invoice_description_2.txt

A single-image file may drop ``images:`` and put ``file``/``sha256``/``prompts``
at the top level. A directory can be given: all ``*.yml``/``*.yaml``/``*.json``
files below it are merged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .formats import FORMATS, Parsed, get_format

SCHEMA_VERSION = 1

#: Built-in binding of the prompts shipped in prompts.yml to output formats.
#: Resolution order for a prompt: ground-truth ``prompt_specs`` > ``format`` key of
#: the prompt in the run report (copied from prompts.yml) > this table > "text".
DEFAULT_PROMPT_FORMATS = {
    "json-bboxes": "bbox_items",
    "plain-text-ocr": "text",
    "image-description": "text",
    "image-facts": "fact_lines",
    "image-facts-structured": "fact_lines",
    "image-facts-unstructured": "text",
    "image-facts-json": "fact_json",
    "empty": "text",
}

ENTRY_COMMON_KEYS = {"same_as", "draft", "notes", "language", "format", "reference_model"}
IMAGE_KEYS = {"file", "sha256", "prompts", "notes", "language", "tags"}


@dataclass
class PromptSpec:
    name: str
    format: str | None = None
    prompt_sha256: str | None = None
    description: str | None = None


@dataclass
class Reference:
    parsed: Parsed
    draft: bool = False
    origin: str = ""                 # "<gt file>:<image>:<prompt>[#n]"


@dataclass
class GTEntry:
    file: str
    prompt: str
    references: list[Reference]
    language: str | None = None
    via: str | None = None           # prompt name when the entry comes from same_as

    @property
    def is_draft(self) -> bool:
        return any(r.draft for r in self.references)


@dataclass
class GroundTruth:
    sources: list[Path]
    sha256: str
    prompt_specs: dict[str, PromptSpec]
    images: dict[str, dict]                       # file -> image header (sha256, language, ...)
    raw_entries: dict[tuple[str, str], tuple[Any, Path]]  # (file, prompt) -> (raw entry, source)
    reference_models: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    def format_for(self, prompt: str, report_prompts: dict | None = None) -> str:
        spec = self.prompt_specs.get(prompt)
        if spec and spec.format:
            return spec.format
        rp = (report_prompts or {}).get(prompt) or {}
        if rp.get("format"):
            return rp["format"]
        return DEFAULT_PROMPT_FORMATS.get(prompt, "text")

    def prompts_for(self, file: str) -> list[str]:
        return sorted(p for (f, p) in self.raw_entries if f == file)

    def entry(self, file: str, prompt: str, report_prompts: dict | None = None) -> GTEntry | None:
        """Resolved ground truth of one (image, prompt), or None if there is none."""
        seen = []
        current = prompt
        while True:
            key = (file, current)
            if key not in self.raw_entries:
                return None
            raw, src = self.raw_entries[key]
            if isinstance(raw, dict) and "same_as" in raw:
                seen.append(current)
                current = raw["same_as"]
                if current in seen:
                    raise ValueError("same_as loop for {}: {}".format(file, " -> ".join(seen + [current])))
                continue
            break
        default_fmt = self.format_for(current, report_prompts)
        image = self.images.get(file, {})
        refs = []
        alts = [{"text": a} if isinstance(a, str) else a for a in (raw if isinstance(raw, list) else [raw])]
        for n, alt in enumerate(alts):
            # an entry may override the format, e.g. give plain text for a json prompt
            fmt = get_format(alt.get("format") or default_fmt)
            parsed = fmt.parse_reference(alt, lambda e, k, _src=src: _load_text(e, k, _src))
            refs.append(Reference(parsed=parsed, draft=bool(alt.get("draft", False)),
                                  origin="{}:{}:{}{}".format(src.name, file, current,
                                                             "#{}".format(n) if len(alts) > 1 else "")))
        lang = alts[0].get("language") or image.get("language")
        return GTEntry(file=file, prompt=prompt, references=refs, language=lang,
                       via=current if current != prompt else None)


def _load_text(entry: dict, key: str, src: Path) -> str | None:
    if key in entry and entry[key] is not None:
        return str(entry[key])
    file_key = key + "_file"
    if file_key in entry:
        p = Path(entry[file_key])
        if not p.is_absolute():
            p = src.parent / p
        return p.read_text(encoding="utf-8")
    return None


def _read_any(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _collect(paths: list[str | Path]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in (".yml", ".yaml", ".json") and q.is_file())
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


def load_ground_truth(paths: list[str | Path] | str | Path) -> GroundTruth:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    sources = _collect(paths)
    if not sources:
        raise ValueError("No ground-truth file found in {}".format(", ".join(map(str, paths))))

    h = hashlib.sha256()
    specs: dict[str, PromptSpec] = {}
    images: dict[str, dict] = {}
    entries: dict[tuple[str, str], tuple[Any, Path]] = {}
    reference_models = set()
    errors: list[str] = []
    warnings: list[str] = []

    for src in sources:
        h.update(src.read_bytes())
        try:
            doc = _read_any(src)
        except Exception as e:  # noqa: BLE001
            errors.append("{}: cannot parse ({})".format(src, e))
            continue
        if doc is None:
            continue
        if not isinstance(doc, dict):
            errors.append("{}: top level must be a mapping".format(src))
            continue
        version = doc.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            errors.append("{}: unsupported schema_version {} (expected {})".format(src, version, SCHEMA_VERSION))
            continue

        for name, spec in (doc.get("prompt_specs") or {}).items():
            spec = spec or {}
            if isinstance(spec, str):
                spec = {"format": spec}
            if spec.get("format") and spec["format"] not in FORMATS:
                errors.append("{}: prompt_specs.{}.format '{}' unknown (known: {})".format(
                    src, name, spec["format"], ", ".join(sorted(FORMATS))))
            old = specs.get(name)
            new = PromptSpec(name=name, format=spec.get("format"), prompt_sha256=spec.get("prompt_sha256"),
                             description=spec.get("description"))
            if old and (old.format, old.prompt_sha256) != (new.format, new.prompt_sha256):
                errors.append("{}: prompt_specs.{} conflicts with an earlier definition".format(src, name))
            specs[name] = new

        image_docs = doc.get("images")
        if image_docs is None and "file" in doc:
            image_docs = [doc]
        for img in image_docs or []:
            if not isinstance(img, dict) or "file" not in img:
                errors.append("{}: every image needs a 'file' key".format(src))
                continue
            fname = img["file"]
            extra = set(img) - IMAGE_KEYS - {"schema_version", "prompt_specs", "images"}
            if extra:
                warnings.append("{}: image {}: unknown key(s) {}".format(src, fname, ", ".join(sorted(extra))))
            header = {k: img[k] for k in ("sha256", "language", "notes", "tags") if k in img}
            if fname in images and images[fname].get("sha256") and header.get("sha256") \
                    and images[fname]["sha256"] != header["sha256"]:
                errors.append("{}: image {} declared with two different sha256".format(src, fname))
            images.setdefault(fname, {}).update(header)
            for prompt, entry in (img.get("prompts") or {}).items():
                key = (fname, prompt)
                if key in entries:
                    errors.append("{}: duplicate ground truth for image {} / prompt {} (also in {})".format(
                        src, fname, prompt, entries[key][1]))
                    continue
                entries[key] = (entry, src)
                for ref in entry if isinstance(entry, list) else [entry]:
                    model = ref.get("reference_model") if isinstance(ref, dict) else None
                    if isinstance(model, str) and model:
                        reference_models.add(model)

    gt = GroundTruth(sources=sources, sha256=h.hexdigest(), prompt_specs=specs, images=images,
                     raw_entries=entries, reference_models=reference_models, errors=errors, warnings=warnings)
    gt.errors += validate(gt)
    return gt


def validate(gt: GroundTruth) -> list[str]:
    """Structural validation of every entry (independent of any run report)."""
    errs = []
    for (fname, prompt), (raw, src) in sorted(gt.raw_entries.items()):
        where = "{}: {} / {}".format(src.name, fname, prompt)
        if isinstance(raw, dict) and "same_as" in raw:
            target = raw["same_as"]
            if (fname, target) not in gt.raw_entries:
                errs.append("{}: same_as '{}' has no ground truth for this image".format(where, target))
                continue
            seen = [prompt]
            while isinstance(target, str) and target not in seen:
                seen.append(target)
                nxt = gt.raw_entries.get((fname, target), (None,))[0]
                target = nxt.get("same_as") if isinstance(nxt, dict) else None
            if target is not None:
                errs.append("{}: same_as loop ({})".format(where, " -> ".join(seen + [str(target)])))
            continue
        alts = raw if isinstance(raw, list) else [raw]
        if not alts:
            errs.append("{}: empty reference list".format(where))
        for n, alt in enumerate(alts):
            w = where + ("[{}]".format(n) if isinstance(raw, list) else "")
            if isinstance(alt, str):
                continue
            if not isinstance(alt, dict):
                errs.append("{}: reference must be a mapping or a string".format(w))
                continue
            fmt_name = alt.get("format") or gt.format_for(prompt)
            if fmt_name not in FORMATS:
                errs.append("{}: unknown format '{}'".format(w, fmt_name))
                continue
            fmt = FORMATS[fmt_name]
            unknown = set(alt) - set(fmt.reference_keys) - ENTRY_COMMON_KEYS
            if unknown:
                errs.append("{}: unknown key(s) for format {}: {}".format(w, fmt_name, ", ".join(sorted(unknown))))
            errs += ["{}: {}".format(w, e) for e in fmt.validate_reference(alt)]
            for k in ("text_file",):
                if k in alt:
                    p = Path(alt[k])
                    p = p if p.is_absolute() else src.parent / p
                    if not p.is_file():
                        errs.append("{}: {} not found: {}".format(w, k, p))
    return errs


def check_against_report(gt: GroundTruth, report) -> tuple[list[str], set[str]]:
    """Compare a ground truth with a run report.

    Returns (warnings, files whose sha256 does not match the report).
    """
    from .report import prompt_sha256

    warnings, bad_files = [], set()
    for fname, header in gt.images.items():
        rf = report.files.get(fname)
        if rf is None:
            continue
        if header.get("sha256") and rf.get("filehash") and header["sha256"] != rf["filehash"]:
            warnings.append("image {}: sha256 differs between ground truth and run {} - "
                            "the image changed, its ground truth is ignored".format(fname, report.run_id))
            bad_files.add(fname)
    for name, spec in gt.prompt_specs.items():
        rp = report.prompts.get(name)
        if rp is not None and spec.prompt_sha256 and spec.prompt_sha256 != prompt_sha256(rp.get("prompt")):
            warnings.append("prompt {}: text in run {} differs from the one the ground truth was written "
                            "for (prompt_sha256 mismatch)".format(name, report.run_id))
    used_prompts = {r.prompt for r in report.results}
    for p in sorted(used_prompts - {None}):
        if p not in gt.prompt_specs and p not in DEFAULT_PROMPT_FORMATS and not (report.prompts.get(p) or {}).get("format"):
            if any(pp == p for (_, pp) in gt.raw_entries):
                warnings.append("prompt {}: no format declared, compared as plain text".format(p))
    return warnings, bad_files
