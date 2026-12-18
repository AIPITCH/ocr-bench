"""Comparison report writers: JSON (complete), Markdown and HTML (human), CSV (per sample)."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from urllib.parse import quote


def _f(x, digits=3):
    return "-" if x is None else "{:.{}f}".format(x, digits)


def _pct(x):
    return "-" if x is None else "{:.0f}%".format(100 * x)


def _esc(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def write_csv(data: dict, path: Path) -> None:
    metrics = data["metrics"]
    cols = ["run_id", "model", "prompt", "file", "iteration", "status", "format", "format_ok",
            "image_time_spent"]
    mcols = ["{}.{}".format(m["name"], v) for m in metrics for v in m["values"]]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + mcols + ["notes"])
        for s in data["samples"]:
            row = [s.get(c) for c in cols]
            for m in metrics:
                sc = s["scores"].get(m["name"], {})
                row += [sc.get(v) for v in m["values"]]
            w.writerow(row + ["; ".join(s["notes"])])


def _metric_label(m: dict, value: str) -> str:
    return "{} {}".format(m["label"], value)


def _ground_truth(g):
    count = g.get("source_count", len(g.get("sources", [])))
    return f"Ground truth: {count} file(s), {g['images']} image(s), {g['entries']} entries"


def _model(name, g, as_html=False):
    reference = name in g.get("reference_models", [])
    if as_html:
        attr = ' class="reference" title="Ground-truth model"' if reference else ""
        return "<code{}>{}</code>".format(attr, _h(name))
    return "`{}`{}".format(_esc(name), " **GT**" if reference else "")


def _resources(data, *, as_html=False):
    resources = data.get("resources")
    if not resources:
        return []
    out = []

    def section(title, note, headers, rows, colors=None):
        if as_html:
            section_id = title.lower().replace(" ", "-")
            out.append(f'<h2 id="{section_id}">{title}</h2><p>{_h(note)}</p>')
            def cell(i, j, value):
                if headers[j] == "Model":
                    return "<td>{}</td>".format(_model(value, data["inputs"]["ground_truth"], True))
                style = colors[j][i] if colors and j in colors else ""
                return f"<td{style}>{_h(value)}</td>"
            out.append(_table([f"<th>{_h(h)}</th>" for h in headers],
                              ["<tr>" + "".join(cell(i, j, x) for j, x in enumerate(row)) + "</tr>"
                               for i, row in enumerate(rows)]))
        else:
            out.extend(["## " + title, "", note, "", "| " + " | ".join(headers) + " |",
                        "|" + "---|" * len(headers)])
            for row in rows:
                cells = [_model(x, data["inputs"]["ground_truth"]) if h == "Model" else _esc(x)
                         for h, x in zip(headers, row)]
                out.append("| " + " | ".join(cells) + " |")
            out.append("")

    def gib(n):
        return _f(n / 2**30, 2) if n is not None else "-"

    gpu_rows = [[d["index"], d["name"], gib(d["total_bytes"]), d["driver"]]
                for d in resources["evaluation_gpus"]]
    section("GPU configuration", "NVIDIA devices on the evaluation machine.",
            ["GPU", "Device", "Total VRAM (GiB)", "Driver"], gpu_rows or [["-", "Unavailable", "-", "-"]])
    rows = []
    for m in resources["models"]:
        t = m["task_seconds"]
        rows.append([m["run_id"], m["model"], gib(m["max_vram_bytes"]), _f(m["load_seconds"]),
                     _f(m["run_seconds"]), f"{t['n']}/{m['results']}"] +
                    [_f(t.get(k)) for k in ("min", "mean", "median", "max", "std")])
    colors = {}
    if as_html:
        for j in (2, 3, 4, 6, 7, 8, 9, 10):
            colors[j] = _cost_colors([float(row[j]) if row[j] != "-" else None for row in rows])
        colors[5] = [_heat(m["task_seconds"]["n"] / m["results"], {}) for m in resources["models"]]
    section("Model resource statistics",
            "Full OCR runs for selected models, before prompt, file or ground-truth filtering. "
            "VRAM is the largest reported allocation, not a monitored peak. Execution excludes loading. "
            "Task times include failures and may overlap. Missing measurements appear as '-'.",
            ["Run", "Model", "VRAM (GiB)", "Load (s)", "Execution (s)", "Timed / total",
             "Min (s)", "Mean (s)", "Median (s)", "Max (s)", "SD (s)"], rows, colors)
    note = "Evaluation wall time (before rendering): {} s. Evaluator peak RAM (RSS, excluding hub): {} GiB.".format(
        _f(resources["evaluation_seconds"]), gib(resources["evaluator_peak_rss_bytes"]))
    out.extend([f"<p>{note}</p>"] if as_html else [note, ""])
    return out


def render_markdown(data: dict) -> str:
    metrics = data["metrics"]
    out = ["# OCR bench: comparison with ground truth", ""]
    if data["settings"].get("dry_run"):
        out += ["**EVALUATION DRY RUN: mock metric values, not measured scores.**", ""]
    inp = data["inputs"]
    for r in inp["run_reports"]:
        out.append("- Run report: `{}` (run {}, {} model(s), {} prompt(s), {} file(s))".format(
            r["path"], r["run_id"], len(r["models"]), len(r["prompts"]), r["files"]))
    g = inp["ground_truth"]
    out.append("- " + _ground_truth(g))
    if g.get("reference_models"):
        out.append("- **GT** = ground-truth model: " + ", ".join("`{}`".format(_esc(m)) for m in g["reference_models"]))
    out.append("- Generated: {} by ocr-eval {}".format(data["generated_at"], data["tool"]["version"]))
    st = data["settings"]
    out.append("- Failed runs (error/timeout): {}".format(
        "scored as empty answers" if st["failures"] == "empty" else "left out of the averages"))
    out.append("")

    out += _resources(data)
    out += ["## Metrics", ""]
    out.append("| Metric | Description | Values | Range | Settings |")
    out.append("|---|---|---|---|---|")
    for m in metrics:
        cfg = ", ".join("{}={}".format(k, v) for k, v in m["config"].items()
                        if k not in ("device", "batch_size", "candidate_chunk") and v is not None)
        out.append("| {} | {} | {} | {} | {} |".format(
            m["label"], _esc(m["description"]), ", ".join(m["values"]) + " (primary: {})".format(m["primary"]),
            "{} to {}".format(*m["range"]) if m.get("range") else "-", _esc(cfg)))
    out.append("")

    c = data["counts"]
    out += ["## Coverage", "",
            "| Results in run(s) | Evaluated | No ground truth | Draft only | Image changed | Failed runs |",
            "|---|---|---|---|---|---|",
            "| {} | {} | {} | {} | {} | {} |".format(c.get("results", 0), c.get("evaluated", 0),
                                                   c.get("no_ground_truth", 0), c.get("draft_only", 0),
                                                   c.get("hash_mismatch", 0), c.get("failed", 0)), ""]
    if data["warnings"]:
        out += ["## Warnings", ""] + ["- " + _esc(w) for w in data["warnings"]] + [""]

    out += ["## Results by prompt", "",
            "Scores are averaged over iterations per image, then over images (± = standard deviation "
            "across images). Ranking uses the first applicable metric's primary value.", ""]
    order = [p for r in inp["run_reports"] for p in r["prompts"]]       # prompts.yml order
    prompts = sorted({r["prompt"] for r in data["summary"]},
                     key=lambda p: (order.index(p) if p in order else len(order), p))
    for prompt in prompts:
        rows = [r for r in data["summary"] if r["prompt"] == prompt]
        metrics = [m for m in data["metrics"] if any(m["name"] in r["scores"] for r in rows)]
        first = metrics[0] if metrics else None
        if first:
            rows.sort(key=lambda r: r.get("rank", {}).get(first["name"], 10 ** 6))
        out += ["### {}".format(prompt), "",
                "Format `{}`, {} image(s) with ground truth.".format(rows[0]["format"], rows[0]["files_with_ground_truth"]), ""]
        head = ["#", "Model", "Images", "Runs OK", "Format OK"]
        for m in metrics:
            head += [_metric_label(m, v) for v in m["values"]]
        head += ["Avg time (s)"]
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "---|" * len(head))
        for r in rows:
            cells = [str(r.get("rank", {}).get(first["name"], "-")) if first else "-", _model(r["model"], g),
                     "{}/{}".format(r["files"], r["files_with_ground_truth"]), _pct(r["ok_rate"]),
                     _pct(r["format_ok_rate"])]
            for m in metrics:
                for v in m["values"]:
                    s = r["scores"].get(m["name"], {}).get(v, {})
                    if not s.get("n"):
                        cells.append("-")
                    elif v == m["primary"]:
                        cells.append("**{}** ± {}".format(_f(s["mean"]), _f(s["std"])))
                    else:
                        cells.append(_f(s["mean"]))
            cells.append(_f(r["mean_image_time_spent"], 1))
            out.append("| " + " | ".join(cells) + " |")
        out.append("")

        # per image matrix, primary values
        files = sorted({p["file"] for p in data["per_file"] if p["prompt"] == prompt})
        models = [r["model"] for r in rows]
        if len(files) > 0:
            out += ["Per image ({}; ± = spread over iterations):".format(
                " / ".join("{} {}".format(m["label"], m["primary"]) for m in metrics)), ""]
            out.append("| Image | " + " | ".join(_model(m, g) for m in models) + " |")
            out.append("|---|" + "---|" * len(models))
            cell = {(p["file"], p["model"]): p for p in data["per_file"] if p["prompt"] == prompt}
            for f in files:
                line = ["`{}`".format(_esc(f))]
                for mod in models:
                    p = cell.get((f, mod))
                    if not p:
                        line.append("-")
                        continue
                    vals = []
                    for m in metrics:
                        s = p["scores"].get(m["name"], {}).get(m["primary"], {})
                        if not s.get("n"):
                            vals.append("-")
                        else:
                            vals.append(_f(s["mean"]) + (" ±{}".format(_f(s["std"], 2))
                                                         if s["n"] > 1 and round(s["std"], 2) > 0 else ""))
                    flag = "" if p["status"].get("ok", 0) == p["iterations"] else " ⚠"
                    line.append(" / ".join(vals) + flag)
                out.append("| " + " | ".join(line) + " |")
            out += ["", "⚠ = at least one iteration failed (error or timeout).", ""] \
                if any(p["status"].get("ok", 0) != p["iterations"] for p in cell.values()) else [""]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- html
def _h(x) -> str:
    return html.escape("" if x is None else str(x))


def _heat(v, m: dict) -> str:
    """Cell background for a score: red (worst) to green (best) over the metric range."""
    if v is None:
        return ""
    lo, hi = m.get("range") or (0, 1)
    t = min(max((v - lo) / ((hi - lo) or 1), 0), 1)
    if not m.get("higher_is_better", True):
        t = 1 - t
    return ' style="background: hsla({:.0f}, 65%, 50%, 0.28)"'.format(120 * t)


def _cost_colors(values):
    measured = [v for v in values if v is not None]
    if not measured or min(measured) == max(measured):
        return [""] * len(values)
    scale = {"range": (min(measured), max(measured)), "higher_is_better": False}
    return [_heat(v, scale) for v in values]


def _table(head: list[str], rows: list[str], sortable: bool = True) -> str:
    return '<div class="wrap"><table{}><thead><tr>{}</tr></thead><tbody>{}</tbody></table></div>'.format(
        ' class="sortable"' if sortable else "", "".join(head), "".join(rows))


def render_html(data: dict) -> str:
    """Standalone HTML page (no external resources): the Markdown report plus colours, sorting and samples."""
    inp, c, st = data["inputs"], data["counts"], data["settings"]
    order = [p for r in inp["run_reports"] for p in r["prompts"]]       # prompts.yml order
    prompts = sorted({r["prompt"] for r in data["summary"]},
                     key=lambda p: (order.index(p) if p in order else len(order), p))
    style = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    script = Path(__file__).with_name("report.js").read_text(encoding="utf-8")
    links = ['<a href="#overview">Overview</a>']
    if data["warnings"]:
        links.append('<a href="#warnings">Warnings</a>')
    if prompts:
        links.append('<span>Results by prompt</span>')
        links.extend(f'<a href="#p-{quote(p)}">{_h(p)}</a>' for p in prompts)
    links.extend(['<span>Reference</span>', '<a href="#metrics">Metrics</a>'])
    if data.get("resources"):
        links.extend(['<a href="#gpu-configuration">GPU configuration</a>',
                      '<a href="#model-resource-statistics">Model resources</a>'])
    out = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           "<title>OCR bench comparison {}</title>".format(_h(", ".join(r["run_id"] for r in inp["run_reports"]))),
           "<style>" + style + "</style></head><body>",
           '<a class="skip" href="#overview">Skip to report</a>',
           '<nav aria-label="Report contents"><a class="brand" href="#overview">OCR Bench</a>',
           '<button id="menu" aria-expanded="false" aria-controls="contents">Contents ▾</button>',
           '<div id="contents">' + "".join(links) + '</div></nav>',
           '<main id="overview"><h1>Comparison with ground truth</h1>',
           '<strong class="bad">EVALUATION DRY RUN: mock metric values, not measured scores.</strong>' if st.get("dry_run") else "",
           "<p>Generated {} by ocr-eval {}. Failed runs (error/timeout) {}.</p>".format(
               _h(data["generated_at"]), _h(data["tool"]["version"]),
               "scored as empty answers" if st["failures"] == "empty" else "left out of the averages"), "<ul>"]
    for r in inp["run_reports"]:
        out.append("<li>Run report <code>{}</code> (run {}, {} model(s), {} prompt(s), {} file(s))</li>".format(
            _h(r["path"]), _h(r["run_id"]), len(r["models"]), len(r["prompts"]), r["files"]))
    g = inp["ground_truth"]
    out.append("<li>" + _h(_ground_truth(g)) + "</li>")
    if g.get("reference_models"):
        out.append("<li>Ground-truth model: " + ", ".join(_model(m, g, True) for m in g["reference_models"])
                   + " (GT marks the reference in all tables)</li>")
    out.append("</ul>")

    out.append('<div class="cards" role="group" aria-label="Coverage">')
    for key, label in (("results", "Results in run(s)"), ("evaluated", "Evaluated"), ("no_ground_truth", "No ground truth"),
                       ("draft_only", "Draft only"), ("hash_mismatch", "Image changed"), ("failed", "Failed runs")):
        out.append('<div class="card"><b>{}</b><span>{}</span></div>'.format(c.get(key, 0), label))
    out.append("</div>")
    if data["warnings"]:
        out.append('<h2 id="warnings">Warnings</h2><ul class="warn">' + "".join("<li>{}</li>".format(_h(w)) for w in data["warnings"])
                   + "</ul>")

    if prompts:
        out.append("<h2>Results by prompt</h2><p>Scores average iterations per image, then images. "
                   "± shows the standard deviation across images. Rank follows the first metric. "
                   "Select a model to inspect its samples.</p>")
    for prompt in prompts:
        rows = [r for r in data["summary"] if r["prompt"] == prompt]
        metrics = [m for m in data["metrics"] if any(m["name"] in r["scores"] for r in rows)]
        first = metrics[0] if metrics else None
        if first:
            rows.sort(key=lambda r: r.get("rank", {}).get(first["name"], 10 ** 6))
        out.append('<section class="prompt" id="p-{0}"><h3>{0}</h3>'
                   '<p><code>{1}</code> · {2} images with ground truth</p>'.format(
                       _h(prompt), _h(rows[0]["format"]), rows[0]["files_with_ground_truth"]))
        if any(len(m["values"]) > 1 for m in metrics):
            out.append('<label class="extra"><input type="checkbox"> Show secondary scores</label>')
        head = ["<th>#</th>", '<th class="l">Model</th>']
        for m in metrics:
            for v in m["values"]:
                attr = ' class="secondary"' if v != m["primary"] else ""
                head.append(f'<th{attr}>{_h(m["label"])}<br>{_h(v)}</th>')
        head.extend(["<th>Images</th>", "<th>Runs OK</th>", "<th>Format OK</th>", "<th>Avg time (s)</th>"])
        trs = []
        times = _cost_colors([r["mean_image_time_spent"] for r in rows])
        for r, time_color in zip(rows, times):
            coverage = r["files"] / r["files_with_ground_truth"] if r["files_with_ground_truth"] else None
            cells = ["<td>{}</td>".format(r.get("rank", {}).get(first["name"], "-") if first else "-"),
                     '<td class="l">{}</td>'.format(_model(r["model"], g, True))]
            for m in metrics:
                for v in m["values"]:
                    s = r["scores"].get(m["name"], {}).get(v, {})
                    if not s.get("n"):
                        attr = ' class="secondary"' if v != m["primary"] else ""
                        cells.append(f'<td{attr} data-v="">-</td>')
                    elif v == m["primary"]:
                        cells.append('<td data-v="{}"{}><b>{}</b> <span class="sd">± {}</span></td>'.format(
                            s["mean"], _heat(s["mean"], m), _f(s["mean"]), _f(s["std"])))
                    else:
                        cells.append('<td class="secondary" data-v="{}"{}>{}</td>'.format(s["mean"], _heat(s["mean"], m), _f(s["mean"])))
            cells.extend([
                "<td{}>{}/{}</td>".format(_heat(coverage, {}), r["files"], r["files_with_ground_truth"]),
                "<td{}>{}</td>".format(_heat(r["ok_rate"], {}), _pct(r["ok_rate"])),
                "<td{}>{}</td>".format(_heat(r["format_ok_rate"], {}), _pct(r["format_ok_rate"])),
                "<td{}>{}</td>".format(time_color, _f(r["mean_image_time_spent"], 1)),
            ])
            trs.append("<tr>" + "".join(cells) + "</tr>")
        out.append('<div class="ranking">' + _table(head, trs) + '</div>')

        # per image matrix, primary values, coloured by the first metric
        cell = {(p["file"], p["model"]): p for p in data["per_file"] if p["prompt"] == prompt}
        files, models = sorted({f for (f, _) in cell}), [r["model"] for r in rows]
        if files:
            trs = []
            for f in files:
                tds = ['<td class="l"><code>{}</code></td>'.format(_h(f))]
                for mod in models:
                    p = cell.get((f, mod))
                    if not p:
                        tds.append("<td>-</td>")
                        continue
                    vals = [p["scores"].get(m["name"], {}).get(m["primary"], {}) for m in metrics]
                    txt = " / ".join(_f(s["mean"]) if s.get("n") else "-" for s in vals)
                    v0 = vals[0]["mean"] if vals and vals[0].get("n") else None
                    bad = p["status"].get("ok", 0) != p["iterations"]
                    tds.append('<td data-v="{}"{}{}>{}{}</td>'.format(
                        "" if v0 is None else v0, _heat(v0, metrics[0]) if v0 is not None else "",
                        ' title="at least one iteration failed"' if bad else "", txt,
                        ' <span class="bad">⚠</span>' if bad else ""))
                trs.append("<tr>" + "".join(tds) + "</tr>")
            out.append('<details class="matrix"><summary>Scores by image</summary><p>{} · ⚠ indicates a failed iteration.</p>'.format(
                _h(" / ".join("{} {}".format(m["label"], m["primary"]) for m in metrics))))
            out.append(_table(['<th class="l">Image</th>'] + ['<th>{}</th>'.format(_model(m, g, True)) for m in models],
                              trs) + "</details>")

        # samples: one row per run result, with the beginning of the answer
        samples = [s for s in data["samples"] if s["prompt"] == prompt]
        head = ['<th class="l">Model</th>', '<th class="l">Image</th>', "<th>It.</th>", '<th class="l">Status</th>']
        head += [f'<th>{_h(m["label"])}<br>{_h(m["primary"])}</th>' for m in metrics]
        head += ['<th class="l">Answer (beginning)</th>', '<th class="l">Notes</th>']
        trs = []
        for s in samples:
            tds = ['<td class="l">{}</td>'.format(_model(s["model"], g, True)), '<td class="l"><code>{}</code></td>'.format(
                _h(s["file"])), "<td>{}</td>".format(_h(s["iteration"])),
                '<td class="l{}">{}{}</td>'.format("" if s["status"] == "ok" else " bad", _h(s["status"]),
                                                   "" if s.get("format_ok") is not False else ' <span class="bad">(format)</span>')]
            for m in metrics:
                v = s["scores"].get(m["name"], {}).get(m["primary"])
                tds.append('<td data-v="{}"{}>{}</td>'.format("" if v is None else v, _heat(v, m), _f(v)))
            tds += ['<td class="l"><pre>{}</pre></td>'.format(_h(s.get("candidate_preview"))),
                    '<td class="wrap">{}</td>'.format(_h("; ".join(s["notes"])))]
            trs.append("<tr>" + "".join(tds) + "</tr>")
        out.append('<details class="samples"><summary>Samples ({})</summary>'.format(len(samples)))
        out.append('<div class="filters"><label>Model<select class="model"><option value="">All models</option>'
                   + "".join(f'<option value="{_h(m)}">{_h(m)}</option>' for m in sorted({s["model"] for s in samples}))
                   + '</select></label><label>Status<select class="status"><option value="">All statuses</option>'
                   + "".join(f'<option>{_h(status)}</option>' for status in sorted({s["status"] for s in samples}))
                   + '</select></label><label>Search samples<input type="search" placeholder="Image, answer or notes"></label>'
                   '<button class="clear">Clear filters</button></div>'
                   '<div class="pager"><output></output><button class="prev">Previous</button>'
                   '<button class="next">Next</button></div>')
        out.append(_table(head, trs) + '</details></section>')
    out.append('<h2 id="metrics">Metrics</h2>')
    rows = []
    for m in data["metrics"]:
        cfg = ", ".join("{}={}".format(k, v) for k, v in m["config"].items()
                        if k not in ("device", "batch_size", "candidate_chunk") and v is not None)
        rows.append('<tr><td class="l"><b>{}</b></td><td class="desc">{}</td><td class="l">{} (primary: {})</td>'
                    '<td>{}</td><td class="wrap"><code>{}</code></td></tr>'.format(
                        _h(m["label"]), _h(m["description"]), _h(", ".join(m["values"])), _h(m["primary"]),
                        "{} to {}".format(*m["range"]) if m.get("range") else "-", _h(cfg)))
    out.append(_table(['<th class="l">Metric</th>', '<th class="l">Description</th>', '<th class="l">Values</th>',
                       "<th>Range</th>", '<th class="l">Settings</th>'], rows, sortable=False))

    out += _resources(data, as_html=True)
    out.append("</main><script>" + script + "</script></body></html>")
    return "\n".join(out) + "\n"


def write_all(data: dict, out_dir: Path, stem: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / (stem + ".json"), "md": out_dir / (stem + ".md"), "html": out_dir / (stem + ".html"),
             "csv": out_dir / (stem + "_samples.csv")}
    write_json(data, paths["json"])
    paths["md"].write_text(render_markdown(data), encoding="utf-8")
    paths["html"].write_text(render_html(data), encoding="utf-8")
    write_csv(data, paths["csv"])
    return paths
