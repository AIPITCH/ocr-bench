"""Evaluation engine: run reports + ground truth + metrics -> comparison data."""

from __future__ import annotations

import datetime
import csv
import subprocess
import time
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from . import __version__
from .formats import Parsed, get_format
from .groundtruth import GroundTruth, check_against_report
from .metrics import Metric, Pair
from .metrics.embeddinggemma2 import FACT_PROMPTS, EmbeddingGemma2Facts, fact_scores, split_facts
from .report import RunReport
from .textutil import Normalization


@dataclass
class Settings:
    normalization: Normalization = field(default_factory=Normalization)
    failures: str = "empty"          # "empty": error/timeout scored as an empty answer; "skip": left out
    include_drafts: bool = False      # score against references marked draft: true
    ignore_hash: bool = False         # keep ground truth whose image sha256 differs from the run
    models: list[str] | None = None   # filters (None = all)
    prompts: list[str] | None = None
    files: list[str] | None = None
    sample_keys: set[tuple] | None = None
    preview_chars: int = 160
    dry_run: bool = False


@dataclass
class Sample:
    run_id: str
    model: str
    file: str
    prompt: str
    iteration: int
    status: str
    format: str
    format_ok: bool | None
    notes: list[str]
    candidate_text: str | None          # None when the run failed
    references: list[str]
    reference_origins: list[str]
    image_time_spent: float | None
    task_id: str | None = None
    gt_via: str | None = None
    parsed_candidate: Parsed | None = None          # structured data for non text-only metrics
    parsed_references: list[Parsed] = field(default_factory=list)
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    best_reference: dict[str, int] = field(default_factory=dict)

    @property
    def key(self):
        return (self.model, self.prompt, self.file)


def _log(msg: str) -> None:
    sys.stderr.write(msg + "\n")


def build_samples(reports: list[RunReport], gt: GroundTruth, settings: Settings) -> tuple[list[Sample], dict, list[str]]:
    norm = settings.normalization
    samples: list[Sample] = []
    counts = Counter({k: 0 for k in ("results", "evaluated", "no_ground_truth", "draft_only", "hash_mismatch",
                                     "failed", "failed_skipped", "no_prompt")})
    warnings: list[str] = []
    drafts: set[tuple[str, str]] = set()      # (image, prompt) whose references are all draft: true
    for report in reports:
        if report.dry_run:
            warnings.append(f"DRY RUN: {report.run_id} contains mock responses, not benchmark measurements.")
        w, bad_files = check_against_report(gt, report)
        warnings += w
        if settings.ignore_hash:
            bad_files = set()
        tasks = defaultdict(list)
        for index, r in enumerate(report.results):
            if settings.sample_keys is not None and (r.model, r.prompt, r.file, r.iteration) not in settings.sample_keys:
                continue
            if settings.models and r.model not in settings.models:
                continue
            if settings.prompts and r.prompt not in settings.prompts:
                continue
            if settings.files and r.file not in settings.files:
                continue
            counts["results"] += 1
            if r.prompt is None:
                counts["no_prompt"] += 1
                continue
            entry = gt.entry(r.file, r.prompt, report.prompts)
            if entry is None:
                counts["no_ground_truth"] += 1
                continue
            if r.file in bad_files:
                counts["hash_mismatch"] += 1
                continue
            refs = [ref for ref in entry.references if settings.include_drafts or not ref.draft]
            if not refs:
                counts["draft_only"] += 1
                drafts.add((r.file, r.prompt))
                continue
            fmt_name = "text" if r.prompt == "image-facts-unstructured" else gt.format_for(r.prompt, report.prompts)
            fmt = get_format(fmt_name)
            parsed = None
            if r.status == "ok":
                parsed = fmt.parse_response(r.response)
                cand, fok, notes = norm(parsed.text), parsed.format_ok, list(parsed.notes)
            else:
                cand, fok = None, None
                notes = [r.status + (": " + r.error_message if r.error_message else "")]
                counts["failed"] += 1
                if settings.failures == "skip":
                    counts["failed_skipped"] += 1
                    continue
            if report.dry_run:
                notes.append("DRY RUN: mock response")
            counts["evaluated"] += 1
            tasks[r.model, r.prompt, r.file, r.iteration].append(r.task_id or "results[{}]".format(index))
            samples.append(Sample(
                run_id=r.run_id, task_id=r.task_id, model=r.model, file=r.file, prompt=r.prompt, iteration=r.iteration,
                status=r.status, format=fmt_name, format_ok=fok, notes=notes, candidate_text=cand,
                references=[norm(ref.parsed.text) for ref in refs],
                reference_origins=[ref.origin for ref in refs],
                image_time_spent=r.image_time_spent, gt_via=entry.via,
                parsed_candidate=parsed, parsed_references=[ref.parsed for ref in refs],
            ))
        duplicates = ["  model={}, prompt={}, file={}, iteration={}, tasks: {}".format(*key, ", ".join(map(str, ids)))
                      for key, ids in tasks.items() if len(ids) > 1]
        if duplicates:
            raise ValueError("{} duplicate sample group(s) in {}:\n{}".format(
                len(duplicates), report.path, "\n".join(duplicates[:10])))
    if drafts:
        warnings.append("{} result(s) not evaluated: the ground truth of {} image/prompt entr(y/ies) is still "
                        "marked 'draft: true' (review it, then remove the markers with 'validate-gt "
                        "--accept-drafts', or use --include-drafts): {}".format(
                            counts["draft_only"], len(drafts), ", ".join("{} ({})".format(f, p) for f, p in sorted(drafts))))
    return samples, dict(counts), warnings


def run_metric(metric: Metric, samples: list[Sample], alignments=None) -> None:
    """Score every sample with one metric (failed runs are scored as empty answers)."""
    pairs: list[Pair] = []
    index: list[tuple[int, int]] = []           # (sample idx, reference idx) per pair
    unique: dict[tuple[str, str], int] = {}
    for si, s in enumerate(samples):
        if not metric.applies_to(s.format):
            continue
        cand = s.candidate_text if s.candidate_text is not None else ""
        for ri, ref in enumerate(s.references):
            key = (cand, ref)
            if metric.text_only and key in unique:
                index.append((si, unique[key]))
                continue
            unique[key] = len(pairs)
            pairs.append(Pair(candidate=s.parsed_candidate or Parsed("", format=s.format, format_ok=False),
                              reference=s.parsed_references[ri],
                              candidate_text=cand, reference_text=ref,
                              meta={"model": s.model, "file": s.file, "prompt": s.prompt, "format": s.format,
                                    "iteration": s.iteration, "run_id": s.run_id}))
            index.append((si, unique[key]))
    if not pairs:
        return
    _log("  {}: {} pair(s) to score ({} distinct)".format(metric.name, len(index), len(pairs)))
    if alignments is None:
        values = metric.score(pairs)
    else:
        aligned = [alignments[p.candidate_text, p.reference_text] for p in pairs]
        scores = None
        if metric.name != "embeddinggemma2_facts":
            # Score distinct aligned pairs once; repeated facts still count separately.
            keys = list(dict.fromkeys(key for _, _, matches in aligned for key in matches))
            matched = [Pair(Parsed(c), Parsed(r), c, r) for c, r in keys]
            scores = dict(zip(keys, metric.score(matched)))
        values = [None if scores is not None and any(math.isnan(scores[k][metric.primary]) for k in matches)
                  else fact_scores(n, m, matches, scores) for n, m, matches in aligned]
    per_sample: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    counters = Counter()
    for si, pi in index:
        ri = counters[si]
        counters[si] += 1
        if values[pi] is None or math.isnan(values[pi][metric.primary]):
            samples[si].notes.append(f"{metric.name}: reference {ri + 1} unavailable; excluded from scoring")
            continue
        per_sample[si].append((ri, values[pi]))
    for si, lst in per_sample.items():
        pick = max if metric.higher_is_better else min
        ri, best = pick(lst, key=lambda t: t[1][metric.primary])
        samples[si].scores[metric.name] = best
        samples[si].best_reference[metric.name] = ri


def _stats(xs: list[float]) -> dict[str, float | int]:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return {"n": 0}
    return {"mean": statistics.fmean(xs), "std": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
            "min": min(xs), "max": max(xs), "n": len(xs)}


def aggregate(samples: list[Sample], metrics: list[Metric], gt: GroundTruth, reports: list[RunReport],
              settings: Settings) -> tuple[list[dict], list[dict]]:
    # 1. per (model, prompt, file): average over iterations
    groups: dict[tuple, list[Sample]] = defaultdict(list)
    for s in samples:
        groups[s.key].append(s)
    per_file = []
    for (model, prompt, file), ss in sorted(groups.items()):
        scores = {}
        for m in metrics:
            vals = {v: _stats([s.scores[m.name][v] for s in ss if m.name in s.scores and v in s.scores[m.name]])
                    for v in m.values}
            if any(st.get("n") for st in vals.values()):
                scores[m.name] = vals
        per_file.append({"model": model, "prompt": prompt, "file": file, "format": ss[0].format,
                         "iterations": len(ss), "status": dict(Counter(s.status for s in ss)),
                         "format_ok": sum(1 for s in ss if s.format_ok) , "scores": scores})

    # 2. per (prompt, model): average over files of the per-file means
    gt_files_by_prompt: dict[str, set] = defaultdict(set)
    for (f, p) in gt.raw_entries:
        if any(f in r.files for r in reports) and (not settings.files or f in settings.files):
            gt_files_by_prompt[p].add(f)
    by_pm: dict[tuple, list[dict]] = defaultdict(list)
    for row in per_file:
        by_pm[(row["prompt"], row["model"])].append(row)
    summary = []
    for (prompt, model), rows in sorted(by_pm.items()):
        ss = [s for s in samples if s.prompt == prompt and s.model == model]
        ok = [s for s in ss if s.status == "ok"]
        scores = {}
        for m in metrics:
            vals = {v: _stats([r["scores"][m.name][v]["mean"] for r in rows
                               if m.name in r["scores"] and r["scores"][m.name][v].get("n")])
                    for v in m.values}
            if any(st.get("n") for st in vals.values()):
                scores[m.name] = vals
        times = [s.image_time_spent for s in ss if s.image_time_spent is not None]
        expected = len(gt_files_by_prompt.get(prompt, ())) or len(rows)
        summary.append({
            "prompt": prompt, "model": model, "format": rows[0]["format"],
            "files": len(rows), "files_with_ground_truth": expected,
            "samples": len(ss),
            "ok_rate": len(ok) / len(ss) if ss else None,
            "format_ok_rate": (sum(1 for s in ok if s.format_ok) / len(ok)) if ok else None,
            "status": dict(Counter(s.status for s in ss)),
            "mean_image_time_spent": statistics.fmean(times) if times else None,
            "scores": scores,
        })
    # ranks inside each prompt, per metric primary value
    for m in metrics:
        for prompt in {r["prompt"] for r in summary}:
            rows = [r for r in summary if r["prompt"] == prompt and m.name in r["scores"]
                    and r["scores"][m.name][m.primary].get("n")]
            rows.sort(key=lambda r: r["scores"][m.name][m.primary]["mean"], reverse=m.higher_is_better)
            for rank, r in enumerate(rows, 1):
                r.setdefault("rank", {})[m.name] = rank
    return summary, per_file


def check_merge(target, samples, metrics, settings):
    def metric_specs(items):
        return {m["name"]: (m["config"], m["values"], m["primary"], m["higher_is_better"])
                for m in items}

    if metric_specs(target["metrics"]) != metric_specs(m.info() for m in metrics):
        raise ValueError("metrics or metric options differ from --target")
    for name, value in settings.items():
        if name != "filters" and target["settings"][name] != value:
            raise ValueError("{} differs from --target".format(name))
    existing = defaultdict(list)
    for s in target["samples"]:
        existing[s["model"], s["prompt"], s["file"], s["iteration"]].append(s.get("task_id") or "run " + str(s["run_id"]))
    for s in samples:
        key = (*s.key, s.iteration)
        if len(existing[key]) > 1:
            raise ValueError("ambiguous --target: model={}, prompt={}, file={}, iteration={}, tasks: {}".format(
                *key, ", ".join(map(str, existing[key]))))


def merge_evaluation(target, data, gt, reports, settings):
    """Keep unselected scores and rebuild the report from the combined samples."""
    def key(s):
        return s["model"], s["prompt"], s["file"], s["iteration"]

    incoming = {key(s): s for s in data["samples"]}
    samples = target["samples"][:]
    replaced = 0
    for i, old in enumerate(samples):
        if key(old) in incoming:
            new = incoming.pop(key(old))
            samples[i] = new
            replaced += 1
    samples.extend(incoming.values())
    _log("Added {} sample(s), updated {} sample(s)".format(len(incoming), replaced))
    data["samples"] = samples
    counts = data["counts"]
    counts.update(target["counts"])
    counts["results"] += len(incoming)
    counts["evaluated"] = len(samples)
    counts["failed"] = counts["failed_skipped"] + sum(s["status"] != "ok" for s in samples)
    data["warnings"] = sorted(set(target["warnings"] + data["warnings"]))
    for field in ("model", "prompt", "file"):
        data["settings"]["filters"][field + "s"] = sorted({s[field] for s in samples})

    for section, field, keys in (("inputs", "run_reports", ("run_id",)),
                                 ("resources", "models", ("run_id", "model"))):
        rows = target[section][field] + data[section][field]
        data[section][field] = list({tuple(r[k] for k in keys): r for r in rows}.values())

    # Only the fields used by aggregate are needed, not the original OCR responses.
    rows = [SimpleNamespace(key=key(s)[:3], **s) for s in samples]
    metrics = [SimpleNamespace(**m) for m in data["metrics"]]
    summary, data["per_file"] = aggregate(rows, metrics, gt, reports, settings)
    expected = {r["prompt"]: r["files_with_ground_truth"] for r in target["summary"]}
    for row in summary:
        row["files_with_ground_truth"] = max(row["files_with_ground_truth"], expected.get(row["prompt"], 0),
                                             len({s["file"] for s in samples if s["prompt"] == row["prompt"]}))
    data["summary"] = summary


def _local_gpus():
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=4, text=True)
        return [dict(index=int(i), name=name, total_bytes=int(mib) * 2**20, driver=driver)
                for i, name, mib, driver in csv.reader(raw.splitlines(), skipinitialspace=True)]
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return []


def _resource_rows(reports, settings):
    for report in reports:
        groups = defaultdict(list)
        for result in report.results:
            if not settings.models or result.model in settings.models:
                groups[result.model].append(result)
        for model, results in groups.items():
            meta = report.models.get(model, {})
            times = [r.image_time_spent for r in results if r.image_time_spent is not None]
            stats = _stats(times)
            if times:
                stats["median"] = statistics.median(times)
            yield dict(run_id=report.run_id, model=model, results=len(results),
                       max_vram_bytes=max((r.vram_usage for r in results if r.vram_usage is not None), default=None),
                       load_seconds=meta.get("load_time_spent"), run_seconds=meta.get("run_time_spent"),
                       task_seconds=stats)


def evaluate(reports: list[RunReport], gt: GroundTruth, metrics: list[Metric], settings: Settings, target=None) -> dict[str, Any]:
    local_gpus = _local_gpus()
    started = time.perf_counter()
    samples, counts, warnings = build_samples(reports, gt, settings)
    warnings = list(gt.warnings) + warnings
    _log("{} sample(s) to evaluate ({} result(s) in run report(s))".format(len(samples), counts.get("results", 0)))
    fact_samples = [s for s in samples if s.prompt in FACT_PROMPTS]
    other_samples = [s for s in samples if s.prompt not in FACT_PROMPTS]
    builtin = ("embeddinggemma2", "embeddinggemma2_facts", "bertscore", "spice")
    selected = {m.name: m for m in metrics}
    if fact_samples and any(name in selected for name in builtin):
        matcher = selected.get("embeddinggemma2_facts")
        if not matcher:
            # A cosine-only request becomes fact F1 for these prompts.
            cosine = selected.get("embeddinggemma2")
            options = cosine.config if cosine else {"hub_url": next(
                m.config["hub_url"] for m in metrics if m.name in builtin)}
            matcher = EmbeddingGemma2Facts(**options)
            metrics = list(metrics)
            metrics.insert(metrics.index(cosine) + 1 if cosine else len(metrics), matcher)
        if not other_samples:
            metrics = [m for m in metrics if m.name != "embeddinggemma2"]
    options = {"dry_run": settings.dry_run, "normalization": settings.normalization.as_dict(), "failures": settings.failures,
               "include_drafts": settings.include_drafts, "ignore_hash": settings.ignore_hash,
               "filters": {"models": settings.models, "prompts": settings.prompts, "files": settings.files}}
    if target is not None and samples:
        check_merge(target, samples, metrics, options)
    if fact_samples and any(name in selected for name in builtin) and not settings.dry_run:
        keys = list(dict.fromkeys((s.candidate_text or "", ref) for s in fact_samples for ref in s.references))
        facts = [(split_facts(c, r"\n+"), split_facts(r, r"\n+")) for c, r in keys]
        alignments = dict(zip(keys, matcher.match(facts)))
    if settings.dry_run:
        warnings.append("EVALUATION DRY RUN: mock metric values, not measured scores.")
        rng = random.Random(42)
        for s in samples:
            s.notes.append("EVALUATION DRY RUN: mock metric values")
    for m in metrics:
        if settings.dry_run:
            group = other_samples if m.name == "embeddinggemma2" else samples
            if m.name not in selected:  # automatically added fact matcher
                group = fact_samples
            lo, hi = m.value_range or (0.0, 1.0)
            for s in group:
                if m.applies_to(s.format):
                    s.scores[m.name] = {v: rng.uniform(lo, hi) for v in m.values}
            continue
        try:
            if fact_samples and m.name in builtin:
                if m.name != "embeddinggemma2":
                    run_metric(m, fact_samples, alignments)
                if m.name in selected:
                    run_metric(m, other_samples)
            else:
                run_metric(m, samples)
        finally:
            warnings += m.warnings
            info = m.info()
            m.teardown()
            m._info_cache = info  # type: ignore[attr-defined]
    summary, per_file = aggregate(samples, metrics, gt, reports, settings)
    peak = None
    if sys.platform in ("linux", "darwin"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform == "linux" else 1)
    return {
        "resources": {"models": list(_resource_rows(reports, settings)), "evaluation_gpus": local_gpus,
                      "evaluation_seconds": time.perf_counter() - started, "evaluator_peak_rss_bytes": peak},
        "tool": {"name": "ocr-eval", "version": __version__},
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "inputs": {
            "run_reports": [{"path": str(r.path), "run_id": r.run_id, "sha256": r.sha256,
                             "models": list(r.models), "prompts": list(r.prompts),
                             "files": len(r.files), "gpus": r.gpus, "dry_run": r.dry_run} for r in reports],
            "ground_truth": {"source_count": len(gt.sources), "sha256": gt.sha256,
                             "reference_models": sorted(gt.reference_models),
                             "images": len(gt.images), "entries": len(gt.raw_entries)},
        },
        "settings": options,
        "metrics": [getattr(m, "_info_cache", m.info()) for m in metrics],
        "counts": counts,
        "warnings": sorted(set(warnings)),
        "summary": summary,
        "per_file": per_file,
        "samples": [{
            "run_id": s.run_id, "task_id": s.task_id, "model": s.model, "file": s.file, "prompt": s.prompt, "iteration": s.iteration,
            "status": s.status, "format": s.format, "format_ok": s.format_ok, "notes": s.notes,
            "ground_truth_via": s.gt_via, "references": s.reference_origins,
            "best_reference": s.best_reference, "scores": s.scores, "image_time_spent": s.image_time_spent,
            "candidate_preview": None if s.candidate_text is None else s.candidate_text[:settings.preview_chars],
        } for s in samples],
    }
