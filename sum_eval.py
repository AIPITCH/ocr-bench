#!/usr/bin/env python3

import re
import sys
import json
import argparse
import statistics
from pathlib import Path


parser = argparse.ArgumentParser(description = "Summarize an evaluation (compare.py) JSON report")
parser.add_argument("-f", "--eval-file", type = str, help = "Evaluation file to summarize", required = True)
parser.add_argument("-m", "--models", type = str, help = "Comma-separated model names to keep (default: all)")
parser.add_argument("-p", "--prompts", type = str, help = "Comma-separated prompt names to keep (default: all)")
parser.add_argument("-s", "--metrics", type = str, help = "Comma-separated metric names to keep (default: all)")
parser.add_argument("-a", "--all-values", help = "All values of each metric (e.g. precision, recall), not only the primary one", action = "store_true")
parser.add_argument("-w", "--warnings", help = "Also list warnings and failed or badly formatted samples", action = "store_true")
parser.add_argument("--md", help = "Markdown tables instead of plain text", action = "store_true")
args = parser.parse_args()

eval_file = Path(args.eval_file)

sys.stderr.write("####\n")
sys.stderr.write("Selected evaluation file: {}\n".format(eval_file))
sys.stderr.write("Selected model(s): {}\n".format(args.models or "all"))
sys.stderr.write("Selected prompt(s): {}\n".format(args.prompts or "all"))
sys.stderr.write("Selected metric(s): {}\n".format(args.metrics or "all"))
sys.stderr.write("####\n\n")


def fmt_time(x, digits = 1) -> str:
    return "-" if x is None else "{:.{}f}".format(x, digits)


def fmt_rate(x) -> str:
    return "-" if x is None else "{:.0f}%".format(x * 100)


def fmt_score(stats: dict) -> str:
    if not stats or stats.get('mean') is None:
        return "-"
    return "{:.3f} ± {:.3f}".format(stats['mean'], stats.get('std') or 0)


def print_table(title: str, head: list, rows: list) -> None:
    rows = [[str(c) for c in row] for row in rows]
    if args.md:
        print("## {}\n".format(title))
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for row in rows:
            print("| " + " | ".join(c.replace("|", "\\|") for c in row) + " |")
    else:
        print("{}\n{}".format(title, "=" * len(title)))
        widths = [max(len(c) for c in col) for col in zip(head, *rows)]
        # numbers (12, -0.383 ± 0.025, 95%, 9.5, -) right aligned, text left aligned
        numeric = [all(re.match(r"^-?[\d./]+%?( ± [\d.]+)?$|^-$", row[i]) for row in rows) for i in range(len(head))]
        line = lambda r: "  ".join(c.rjust(w) if numeric[i] else c.ljust(w) for i, (c, w) in enumerate(zip(r, widths)))
        print(line(head).rstrip())
        print("  ".join("-" * w for w in widths))
        for row in rows:
            print(line(row).rstrip())
    print()


with open(eval_file, "r") as f:
    data = json.load(f)

match = re.search(r"^(\d+)_comparison\.json", eval_file.name)
eval_id = match.group(1) if match else eval_file.stem

keep_models = args.models.split(",") if args.models else None
keep_prompts = args.prompts.split(",") if args.prompts else None
keep_metrics = args.metrics.split(",") if args.metrics else None
metrics = [m for m in data['metrics'] if keep_metrics is None or m['name'] in keep_metrics]
summary = [s for s in data['summary']
           if (keep_models is None or s['model'] in keep_models)
           and (keep_prompts is None or s['prompt'] in keep_prompts)]
if not summary or not metrics:
    sys.stderr.write("No evaluation result matches the selected model(s) / prompt(s) / metric(s).\n")
    sys.exit(1)

# prompts and models in report order
prompt_names = list(dict.fromkeys(s['prompt'] for s in summary))
model_names = list(dict.fromkeys(s['model'] for s in summary))
# (metric, value) columns: primary value first
columns = [(m['name'], v) for m in metrics for v in ([m['primary']] + [v for v in m['values'] if v != m['primary']]
                                                    if args.all_values else [m['primary']])]
column_names = [m if v == m else "{} {}".format(m, v) for m, v in columns]
counts = data.get('counts', {})
gt = data['inputs'].get('ground_truth', {})

print_table("Evaluation {}".format(eval_id), ["Item", "Value"], [
    ["Generated", data.get('generated_at', "-")],
    ["Tool", "{} {}".format(data.get('tool', {}).get('name', "-"), data.get('tool', {}).get('version', ""))],
    ["Run reports", ", ".join(r.get('run_id') or r['path'] for r in data['inputs'].get('run_reports', []))],
    ["Ground truth", "{} images, {} entries".format(gt.get('images', "-"), gt.get('entries', "-"))],
    ["Failures", data.get('settings', {}).get('failures', "-")],
    ["Prompts", len(prompt_names)],
    ["Models", len(model_names)],
    ["Results", counts.get('results', "-")],
    ["Evaluated", counts.get('evaluated', "-")],
    ["Failed", counts.get('failed', "-")],
    ["No ground truth", counts.get('no_ground_truth', "-")],
    ["Warnings", len(data.get('warnings', []))],
])

rows = []
for m in metrics:
    # settings changing the score scale (baseline rescaling, matching threshold, language)
    settings = {k: v for k, v in (m.get('config') or {}).items()
                if k in ('rescale_with_baseline', 'baseline', 'lang', 'threshold', 'model', 'model_type') and v is not None}
    rows.append([m['name'], m['primary'], ", ".join(m['values']), "higher" if m['higher_is_better'] else "lower",
                 "{} .. {}".format(*m['range']) if m.get('range') else "-",
                 ", ".join("{}={}".format(k, v) for k, v in settings.items()) or "-"])
print_table("Metrics", ["Metric", "Primary", "Values", "Better", "Range", "Settings"], rows)

# one ranking per prompt, ordered by the first applicable metric
for prompt in prompt_names:
    first = next((m['name'] for m in metrics if any(s['prompt'] == prompt and m['name'] in s['scores']
                                                  for s in summary)), metrics[0]['name'])
    pres = sorted([s for s in summary if s['prompt'] == prompt],
                  key = lambda s: (s.get('rank', {}).get(first) or float('inf'), s['model']))
    rows = []
    for s in pres:
        rows.append([s.get('rank', {}).get(first) or "-", s['model'], s.get('samples', "-"),
                     fmt_rate(s.get('ok_rate')), fmt_rate(s.get('format_ok_rate')), fmt_time(s.get('mean_image_time_spent'))]
                    + [fmt_score(s.get('scores', {}).get(m, {}).get(v)) for m, v in columns])
    print_table("Prompt {} (ranked by {})".format(prompt, first),
                ["Rank", "Model", "Samples", "OK", "Format OK", "Time (s)"] + column_names, rows)

# all prompts: mean rank per metric (scores of different prompts are not comparable)
rows = []
for model in model_names:
    mres = [s for s in summary if s['model'] == model]
    row = [model, len(mres), sum(s.get('samples', 0) for s in mres)]
    for m in metrics:
        ranks = [s['rank'][m['name']] for s in mres if s.get('rank', {}).get(m['name']) is not None]
        row.append(fmt_time(statistics.mean(ranks)) if ranks else "-")
    rows.append(row)
rows.sort(key = lambda r: float(r[3]) if r[3] != "-" else float('inf'))
print_table("Models, mean rank over the prompts (lower is better)", ["Model", "Prompts", "Samples"] + [m['name'] for m in metrics], rows)

if args.warnings:
    if data.get('warnings'):
        print_table("Warnings", ["Warning"], [[w if type(w) is str else json.dumps(w, ensure_ascii = False)] for w in data['warnings']])
    else:
        print("No warnings.\n")
    rows = [[s['model'], s['file'], s.get('prompt') or "-", s.get('iteration', 1), s['status'],
             "-" if s.get('format_ok') is None else s['format_ok'], "; ".join(s.get('notes') or [])[:120]]
            for s in data.get('samples', [])
            if (s['status'] != 'ok' or s.get('format_ok') is False)
            and (keep_models is None or s['model'] in keep_models)
            and (keep_prompts is None or s.get('prompt') in keep_prompts)]
    if rows:
        print_table("Failed or badly formatted samples", ["Model", "File", "Prompt", "Iteration", "Status", "Format OK", "Notes"], rows)
    else:
        print("No failed samples.\n")
