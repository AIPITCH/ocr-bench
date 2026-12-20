"""Command line for ocr_eval (exposed as ./compare.py)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

from . import __version__
from .formats import FORMATS, get_format
from .groundtruth import DEFAULT_PROMPT_FORMATS, SCHEMA_VERSION, check_against_report, load_ground_truth
from .metrics import DEFAULT_METRICS, METRICS, get_metric, load_entry_points, load_plugin
from .report import load_report, prompt_sha256
from .textutil import Normalization


# --------------------------------------------------------------------------- helpers
class _Dumper(yaml.SafeDumper):
    pass


def _str_repr(dumper, value):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


def _list_repr(dumper, value):
    # coordinates ([x, y, ...] and [[x, y], ...]) on one line
    flat = all(isinstance(v, (int, float)) for v in value)
    nested = value and all(isinstance(v, list) and all(isinstance(x, (int, float)) for x in v) for v in value)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=bool(flat or nested))


_Dumper.add_representer(str, _str_repr)
_Dumper.add_representer(list, _list_repr)


def dump_yaml(obj) -> str:
    return yaml.dump(obj, Dumper=_Dumper, allow_unicode=True, sort_keys=False, width=120)


def _csv(v: str | None) -> list[str] | None:
    return [x for x in v.split(",") if x] if v else None


def _load_plugins(args) -> None:
    for e in load_entry_points():
        sys.stderr.write("warning: " + e + "\n")
    for p in args.plugin or []:
        load_plugin(p)


def _metric_setup(args) -> tuple[list, Normalization]:
    cfg = {}
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    metric_cfg = cfg.get("metrics") or {}
    if isinstance(metric_cfg, list):
        metric_cfg = {m: {} for m in metric_cfg}
    names = args.metric or list(metric_cfg) or list(DEFAULT_METRICS)
    per_metric = {n: dict(metric_cfg.get(n) or {}) for n in names}
    for item in args.set or []:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise SystemExit("--set expects metric.option=value, got {}".format(item))
        key, value = item.split("=", 1)
        name, opt = key.split(".", 1)
        if name not in per_metric:
            raise SystemExit("--set {}: metric '{}' is not selected".format(item, name))
        per_metric[name][opt] = yaml.safe_load(value)
    metrics = [get_metric(n, per_metric[n]) for n in names]
    norm = Normalization.from_dict(cfg.get("normalization"))
    return metrics, norm


# --------------------------------------------------------------------------- commands
def _hub_names(reports, gt, target, settings):
    """Match older benchmark IDs to the current routes without changing source files."""
    root = Path(__file__).resolve().parents[1] / "ocr_hub" / "llama-swap"
    aliases = {}
    for path in [root / "config.yaml", *sorted((root / "models.d").glob("*.yaml"))]:
        if path.is_file():
            for name, spec in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("models", {}).items():
                for alias in spec.get("aliases", []):
                    if ":" not in alias and ":" in name:
                        aliases[alias] = name

    def model(name):
        if name.endswith("@ocr_hub"):
            base = name.removesuffix("@ocr_hub")
            return aliases.get(base, base) + "@ocr_hub"
        return name

    gt.reference_models = {model(m) for m in gt.reference_models}
    if settings.models:
        settings.models = [model(m) for m in settings.models]
    for report in reports:
        report.models = {model(m): info for m, info in report.models.items()}
        for result in report.results:
            result.model = model(result.model)
    if target:
        for row in target["samples"] + target["resources"]["models"]:
            row["model"] = model(row["model"])
        for run in target["inputs"]["run_reports"]:
            run["models"] = [model(m) for m in run["models"]]
        for metric in target["metrics"]:
            cfg = metric["config"]
            if cfg.get("model") in aliases and metric["name"] in DEFAULT_METRICS:
                cfg["model"] = aliases[cfg["model"]]
    return aliases


def cmd_evaluate(args) -> int:
    from .engine import Settings, evaluate, merge_evaluation
    from .render import write_all

    _load_plugins(args)
    metrics, norm = _metric_setup(args)
    reports = [load_report(f, legacy_prompt=args.legacy_prompt) for f in args.result_file]
    gt = load_ground_truth(args.ground_truth)
    if gt.errors:
        sys.stderr.write("Ground truth has {} error(s):\n".format(len(gt.errors)))
        for e in gt.errors:
            sys.stderr.write("  - " + e + "\n")
        if not args.force:
            sys.stderr.write("Fix them (see ./compare.py validate-gt) or use --force.\n")
            return 2
    settings = Settings(normalization=norm, failures=args.failures, include_drafts=args.include_drafts,
                        ignore_hash=args.ignore_hash, models=_csv(args.models), prompts=_csv(args.prompts),
                        files=_csv(args.files), dry_run=args.dry_run)
    sys.stderr.write("####\nRun report(s): {}\nGround truth: {}\nMetrics: {}\n####\n".format(
        ", ".join(args.result_file), f"{len(gt.sources)} files, {len(gt.images)} images, {len(gt.raw_entries)} entries",
        ", ".join(m.name for m in metrics)))
    target = None
    if args.target:
        if not (args.add_new or args.update_existing):
            raise ValueError("--target requires --add-new and/or --update-existing")
        if args.name or args.output or len(reports) != 1 or args.target.suffix != ".json":
            raise ValueError("use --target FILE.json with one run report and without -o or -n")
        target = json.loads(args.target.read_text(encoding="utf-8"))
        if not isinstance(target, dict) or target.get("tool", {}).get("name") != "ocr-eval":
            raise ValueError("--target must be an existing evaluation JSON report")
        if target["inputs"]["ground_truth"]["sha256"] != gt.sha256:
            raise ValueError("ground truth differs from --target")
    elif args.add_new or args.update_existing:
        raise ValueError("--add-new and --update-existing require --target FILE.json")
    aliases = _hub_names(reports, gt, target, settings)
    for metric in metrics:
        if metric.name in DEFAULT_METRICS and metric.config.get("model") in aliases:
            metric.config["model"] = aliases[metric.config["model"]]
    if target:
        existing = {(s["model"], s["prompt"], s["file"], s["iteration"]) for s in target["samples"]}
        incoming = {(r.model, r.prompt, r.file, r.iteration) for r in reports[0].results}
        if not args.add_new:
            settings.sample_keys = incoming & existing
        elif not args.update_existing:
            settings.sample_keys = incoming - existing
    data = evaluate(reports, gt, metrics, settings, target)
    if not data["samples"]:
        c = data["counts"]
        sys.stderr.write("Nothing to evaluate: {} result(s) without ground truth (check file names / prompt names), "
                         "{} with draft references only, {} with a changed image.\n".format(
                             c.get("no_ground_truth", 0), c.get("draft_only", 0), c.get("hash_mismatch", 0)))
    stem = args.name or "{}_comparison{}".format("+".join(r.run_id for r in reports), "_dry_run" if args.dry_run else "")
    if target is not None:
        if not data["samples"]:
            sys.stderr.write("No matching samples; target unchanged.\n")
            return 0
        merge_evaluation(target, data, gt, reports, settings)
        paths = write_all(data, args.target.parent, args.target.stem)
    else:
        paths = write_all(data, Path(args.output or "eval_results"), stem)
    for w in data["warnings"]:
        sys.stderr.write("warning: " + w + "\n")
    for kind, p in paths.items():
        sys.stderr.write("Comparison report ({}) written to {}\n".format(kind, p))
    return 0


DRAFT_LINE_RE = re.compile(r"^[ \t]+draft:[ \t]*(true|yes|on)[ \t]*\n", re.M | re.I)
DRAFT_HEADER = ("# Every reference is marked 'draft: true' and is ignored by 'evaluate' until you\n"
                "# check/correct it and remove that line. See GROUND_TRUTH.md.\n")


def _undraft(node):
    if isinstance(node, dict):
        return {k: _undraft(v) for k, v in node.items() if k != "draft"}
    return [_undraft(v) for v in node] if isinstance(node, list) else node


def _accept_drafts(path: Path) -> bool:
    """Remove the 'draft: true' lines (and the init-gt header about them) of a ground-truth file.

    Edits the text (comments and layout are kept); the file is left alone if the result would differ
    from the original data in anything but the draft keys (e.g. a 'draft: true' line inside a text block).
    """
    text = path.read_text(encoding="utf-8")
    new = DRAFT_LINE_RE.sub("", text).replace(DRAFT_HEADER, "")
    if new == text or yaml.safe_load(new) != _undraft(yaml.safe_load(text)):
        return False
    path.write_text(new, encoding="utf-8")
    return True


def cmd_validate(args) -> int:
    gt = load_ground_truth(args.ground_truth)
    problems = list(gt.errors)
    warnings = list(gt.warnings)
    for f in args.result_file or []:
        report = load_report(f)
        w, _ = check_against_report(gt, report)
        warnings += w
        known_files, known_prompts = set(report.files), {r.prompt for r in report.results}
        for (fname, prompt) in gt.raw_entries:
            if fname not in known_files:
                warnings.append("{}: image {} not in run {}".format(f, fname, report.run_id))
            elif prompt not in known_prompts:
                warnings.append("{}: prompt {} (image {}) not in run {}".format(f, prompt, fname, report.run_id))
    drafts = sum(1 for (f_, p) in gt.raw_entries if (e := gt.entry(f_, p)) is not None and e.is_draft) \
        if not problems else 0
    if args.accept_drafts and (drafts or problems):
        if problems:
            problems.append("--accept-drafts: nothing changed, fix the errors first")
        else:
            for src in gt.sources:
                if _accept_drafts(src):
                    print("accepted drafts in " + str(src))
            gt = load_ground_truth(args.ground_truth)
            problems = list(gt.errors)
            drafts = sum(1 for (f_, p) in gt.raw_entries if (e := gt.entry(f_, p)) is not None and e.is_draft) \
                if not problems else 0
            if drafts:
                warnings.append("--accept-drafts: {} draft(s) left, remove their 'draft: true' by hand".format(drafts))
    for w in sorted(set(warnings)):
        print("warning: " + w)
    for e in problems:
        print("error: " + e)
    print("{} file(s), {} image(s), {} entr(y/ies), {} draft(s): {}".format(
        len(gt.sources), len(gt.images), len(gt.raw_entries), drafts, "INVALID" if problems else "OK"))
    return 1 if problems else 0


def merge_references(out, single, images, specs, args):
    """Update only successful (image, prompt) pairs in report-to-gt's YAML layout."""
    if args.force:
        raise SystemExit("--force cannot be combined with --update-existing or --add-new")
    documents, changed = {}, set()

    def read(path):
        if path not in documents:
            documents[path] = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {
                "schema_version": SCHEMA_VERSION}
        return documents[path]

    spec_file = out if single else out / "_prompt_specs.yml"
    root = read(spec_file)
    bindings = root.setdefault("prompt_specs", {})
    by_file = {img["file"]: img for img in root.get("images", [])}
    if single and "file" in root:
        by_file[root["file"]] = root
    added = updated = 0
    for img in images:
        name = img["file"]
        if Path(name).name != name:
            raise SystemExit("expected an image file name, got {}".format(name))
        path = out if single else out / (name + ".gt.yml")
        if single:
            old = by_file.get(name)
            if old is None and args.add_new:
                if "file" in root:
                    raise SystemExit("{} describes only one image".format(out))
                old = {**img, "prompts": {}}
                root.setdefault("images", []).append(old)
        else:
            old = read(path)
            if not path.exists():
                old.update({**img, "prompts": {}})
        if old is None:
            continue
        entries = old.setdefault("prompts", {})
        for p, entry in img["prompts"].items():
            exists = p in entries
            if not (args.update_existing if exists else args.add_new):
                continue
            previous = entries.get(p)
            if isinstance(previous, dict):
                entry = {**{k: previous[k] for k in ("notes", "language") if k in previous}, **entry}
            if previous == entry:
                continue
            if old.get("file") != name or (old.get("sha256") and img["sha256"]
                                          and old["sha256"] != img["sha256"]):
                raise SystemExit("image mismatch for {}".format(name))
            if p not in bindings:
                bindings[p] = specs[p]
                changed.add(spec_file)
            else:
                spec = bindings[p]
                if isinstance(spec, str):
                    spec = {"format": spec}
                for key, value in specs[p].items():
                    if spec.get(key) and spec[key] != value:
                        raise SystemExit("{} differs for prompt {} (use a new prompt name)".format(key, p))
            entries[p] = entry
            changed.add(path)
            if exists:
                updated += 1
            else:
                added += 1

    for path in sorted(changed):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_yaml(documents[path]), encoding="utf-8")
    sys.stderr.write("{} reference(s) updated, {} added\n".format(updated, added))
    return changed


def cmd_init(args) -> int:
    """init-gt (skeletons / drafts) and report-to-gt (a model's answers become the references)."""
    report = load_report(args.result_file)
    convert = args.command == "report-to-gt"
    model = args.model if convert else args.from_model
    run_models = list(dict.fromkeys(r.model for r in report.results))
    if convert and not model:
        if len(run_models) != 1:
            raise SystemExit("the run report holds {} models, choose one with --model ({})".format(
                len(run_models), ", ".join(run_models)))
        model = run_models[0]
    iteration = getattr(args, "iteration", None)
    as_draft = args.draft if convert else True
    prompts = _csv(args.prompts) or [p for p in report.prompts] or sorted({r.prompt for r in report.results if r.prompt})
    files = _csv(args.files) or list(report.files)
    drafts = {}
    if model:
        if model not in run_models:
            raise SystemExit("model {} not in run report (models: {})".format(model, ", ".join(run_models)))
        for r in report.results:      # first successful iteration, unless --iteration is given
            if r.model == model and r.status == "ok" and (r.file, r.prompt) not in drafts \
                    and iteration in (None, r.iteration):
                drafts[(r.file, r.prompt)] = r.response

    specs = {}
    for p in prompts:
        fmt = (report.prompts.get(p) or {}).get("format") or DEFAULT_PROMPT_FORMATS.get(p, "text")
        specs[p] = {"format": fmt}
        if p in report.prompts:
            specs[p]["prompt_sha256"] = prompt_sha256(report.prompts[p].get("prompt"))

    out = Path(args.output)
    single = out.suffix.lower() in (".yml", ".yaml")
    images = []
    for fname in files:
        info = report.files.get(fname, {})
        entries = {}
        for p in prompts:
            if p == "empty" and "plain-text-ocr" in prompts and not model:
                entries[p] = {"same_as": "plain-text-ocr"}
                continue
            fmt = get_format(specs[p]["format"])
            draft = fmt.parse_response(drafts[(fname, p)]) if (fname, p) in drafts else None
            if draft is None and convert:
                sys.stderr.write("warning: no successful answer of {} for {} / {}: no reference written\n".format(
                    model, fname, p))
                continue
            if draft is not None and not draft.format_ok:
                sys.stderr.write("warning: answer of {} for {} / {} does not follow format {} ({})\n".format(
                    model, fname, p, fmt.name, "; ".join(draft.notes)))
            # an answer without structured data (free text, unparsable JSON) is kept as plain text
            entry = fmt.skeleton(draft) if draft is None or draft.data else {"text": draft.text}
            if draft is not None:
                entry["reference_model"] = model
            entries[p] = {**entry, "draft": True} if as_draft else entry
        if entries or not convert:
            images.append({"file": fname, "sha256": info.get("filehash"), "prompts": entries})

    header = "# ocr-bench ground truth (schema v{}), generated from {}{}.\n".format(
        SCHEMA_VERSION, report.path.name,
        " with answers of {}{}".format(model, " as drafts" if as_draft else "") if model else "")
    if as_draft:
        header += DRAFT_HEADER
    else:
        header += "# References are model answers, not human-checked. See GROUND_TRUTH.md.\n"
    written = []
    merging = convert and (args.update_existing or args.add_new)
    if merging:
        written = merge_references(out, single, images, specs, args)
    elif single:
        if out.exists() and not args.force:
            raise SystemExit("{} exists (use --force)".format(out))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(header + dump_yaml({"schema_version": SCHEMA_VERSION, "prompt_specs": specs,
                                           "images": images}), encoding="utf-8")
        written.append(out)
    else:
        out.mkdir(parents=True, exist_ok=True)
        spec_file = out / "_prompt_specs.yml"
        if not spec_file.exists() or args.force:
            spec_file.write_text(header + dump_yaml({"schema_version": SCHEMA_VERSION, "prompt_specs": specs}),
                                 encoding="utf-8")
            written.append(spec_file)
        for img in images:
            f = out / (img["file"] + ".gt.yml")
            if f.exists() and not args.force:
                sys.stderr.write("skipping existing {}\n".format(f))
                continue
            f.write_text(header + dump_yaml({"schema_version": SCHEMA_VERSION, **img}), encoding="utf-8")
            written.append(f)
    for f in written:
        sys.stderr.write("written {}\n".format(f))
    if convert and written:
        errors = load_ground_truth(out if merging else written).errors
        for e in errors:
            sys.stderr.write("error: " + e + "\n")
        return 1 if errors else 0
    return 0


def cmd_list_metrics(args) -> int:
    _load_plugins(args)
    for name, cls in sorted(METRICS.items()):
        print("{}{}  {}".format(name, " (default)" if name in DEFAULT_METRICS else "", cls.description))
        print("    values: {} (primary: {}), {} is better".format(
            ", ".join(cls.values), cls.primary, "higher" if cls.higher_is_better else "lower"))
        if cls.formats:
            print("    formats: " + ", ".join(cls.formats))
        for k, v in cls.default_config.items():
            print("    {}: {}".format(k, v))
    return 0


def cmd_list_formats(args) -> int:
    for name, f in sorted(FORMATS.items()):
        print("{}  {}".format(name, f.description))
        print("    reference keys: {}".format(", ".join(f.reference_keys)))
    print("\nbuilt-in prompt bindings:")
    for p, f in DEFAULT_PROMPT_FORMATS.items():
        print("    {} -> {}".format(p, f))
    return 0


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="compare.py", description="Compare ocr-bench run results with a ground truth.")
    ap.add_argument("--version", action="version", version="ocr-eval " + __version__)
    sub = ap.add_subparsers(dest="command", required=True)

    e = sub.add_parser("evaluate", help="score run report(s) against a ground truth")
    e.add_argument("-d", "--dry-run", action="store_true", help="write mock metric values without scoring")
    e.add_argument("-f", "--result-file", nargs="+", required=True, help="run_results/<ts>_run_results.json (one or more)")
    e.add_argument("-g", "--ground-truth", nargs="+", required=True, help="ground-truth file(s) or directory(ies)")
    e.add_argument("-o", "--output", help="output directory (default: eval_results)")
    e.add_argument("--target", type=Path, metavar="FILE.json", help="existing comparison JSON to update in place")
    e.add_argument("--add-new", action="store_true", help="add missing samples to --target")
    e.add_argument("--update-existing", action="store_true", help="replace matching samples in --target")
    e.add_argument("-n", "--name", help="output file stem (default: <run ids>_comparison)")
    e.add_argument("-M", "--metric", action="append", help="metric to run, repeatable (default: {})".format(
        ", ".join(DEFAULT_METRICS)))
    e.add_argument("-c", "--config", help="YAML file with metric options and text normalization")
    e.add_argument("-s", "--set", action="append", metavar="METRIC.OPTION=VALUE", help="override a metric option")
    e.add_argument("--plugin", action="append", help="extra metric module (.py path or dotted name), repeatable")
    e.add_argument("--models", help="comma-separated model names to keep")
    e.add_argument("--prompts", help="comma-separated prompt names to keep")
    e.add_argument("--files", help="comma-separated image file names to keep")
    e.add_argument("--failures", choices=("empty", "skip"), default="empty",
                   help="error/timeout results: score as empty answers (default) or leave out")
    e.add_argument("--include-drafts", action="store_true", help="also use references marked draft: true")
    e.add_argument("--ignore-hash", action="store_true", help="use ground truth even if the image sha256 changed")
    e.add_argument("--legacy-prompt", help="prompt name to assume for results without one (old reports)")
    e.add_argument("--force", action="store_true", help="run even if the ground truth has validation errors")
    e.set_defaults(func=cmd_evaluate)

    v = sub.add_parser("validate-gt", help="check ground-truth files (optionally against run reports)")
    v.add_argument("-g", "--ground-truth", nargs="+", required=True)
    v.add_argument("-f", "--result-file", nargs="*")
    v.add_argument("--accept-drafts", action="store_true",
                   help="remove the 'draft: true' markers (once reviewed), if the ground truth is valid")
    v.set_defaults(func=cmd_validate)

    i = sub.add_parser("init-gt", help="create ground-truth skeletons from a run report")
    i.add_argument("-f", "--result-file", required=True)
    i.add_argument("-o", "--output", required=True, help="directory (one file per image) or a .yml file")
    i.add_argument("--from-model", help="pre-fill references with this model's answers (as drafts)")
    i.add_argument("--prompts", help="comma-separated prompt names (default: all in the report)")
    i.add_argument("--files", help="comma-separated image names (default: all in the report)")
    i.add_argument("--force", action="store_true", help="overwrite existing files")
    i.set_defaults(func=cmd_init)

    c = sub.add_parser("report-to-gt", help="convert a run report into a ground truth (one model's answers)")
    c.add_argument("-f", "--result-file", required=True)
    c.add_argument("-o", "--output", required=True, help="directory (one file per image) or a .yml file")
    c.add_argument("--model", help="model whose answers become the references (required if the run has several)")
    c.add_argument("--iteration", type=int, help="iteration to take (default: first successful one)")
    c.add_argument("--draft", action="store_true", help="mark references 'draft: true' (to be reviewed)")
    c.add_argument("--prompts", help="comma-separated prompt names (default: all in the report)")
    c.add_argument("--files", help="comma-separated image names (default: all in the report)")
    c.add_argument("--force", action="store_true", help="overwrite existing files")
    c.add_argument("--update-existing", action="store_true", help="replace changed references for existing image/prompt pairs")
    c.add_argument("--add-new", action="store_true", help="add missing image/prompt pairs without replacing references")
    c.set_defaults(func=cmd_init)

    lm = sub.add_parser("list-metrics", help="list available metrics and their options")
    lm.add_argument("--plugin", action="append")
    lm.set_defaults(func=cmd_list_metrics)

    lf = sub.add_parser("list-formats", help="list output formats and prompt bindings")
    lf.set_defaults(func=cmd_list_formats)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as e:      # missing file, bad report / config / metric name...
        sys.stderr.write("error: {}\n".format(e))
        return 2
