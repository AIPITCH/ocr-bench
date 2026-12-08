#!/usr/bin/env python3

import re
import sys
import json
import argparse
import statistics
from pathlib import Path


parser = argparse.ArgumentParser(description = "Summarize a run results JSON report")
parser.add_argument("-f", "--result-file", type = str, help = "Result file to summarize", required = True)
parser.add_argument("-m", "--models", type = str, help = "Comma-separated model names to keep (default: all)")
parser.add_argument("-p", "--prompts", type = str, help = "Comma-separated prompt names to keep (default: all)")
parser.add_argument("-e", "--errors", help = "Also list failed results (error/timeout)", action = "store_true")
parser.add_argument("--md", help = "Markdown tables instead of plain text", action = "store_true")
args = parser.parse_args()

result_file = Path(args.result_file)

sys.stderr.write("####\n")
sys.stderr.write("Selected results file: {}\n".format(result_file))
sys.stderr.write("Selected model(s): {}\n".format(args.models or "all"))
sys.stderr.write("Selected prompt(s): {}\n".format(args.prompts or "all"))
sys.stderr.write("####\n\n")


def fmt_size(n) -> str:
    return "-" if not n else "{:.1f} GB".format(n / 1e9)


def fmt_time(x, digits = 1) -> str:
    return "-" if x is None else "{:.{}f}".format(x, digits)


def answer_length(response) -> int:
    if response is None:
        return 0
    return len(response) if type(response) is str else len(json.dumps(response, ensure_ascii = False))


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
        # numbers (12, 9.5, 2.2 GB, 4/4 9.5s, -) right aligned, text left aligned
        numeric = [all(re.match(r"^[-\d./]+( GB|s)?( -| [-\d.]+s)?$", row[i]) for row in rows) for i in range(len(head))]
        line = lambda r: "  ".join(c.rjust(w) if numeric[i] else c.ljust(w) for i, (c, w) in enumerate(zip(r, widths)))
        print(line(head).rstrip())
        print("  ".join("-" * w for w in widths))
        for row in rows:
            print(line(row).rstrip())
    print()


def time_stats(results: list) -> tuple:
    """Mean, median and max time per image of the successful results."""
    times = [r['image_time_spent'] for r in results if r['status'] == 'ok' and r.get('image_time_spent') is not None]
    if not times:
        return None, None, None
    return statistics.mean(times), statistics.median(times), max(times)


with open(result_file, "r") as f:
    data = json.load(f)

match = re.search(r"^(\d+)_run_results\.json", result_file.name)
result_id = match.group(1) if match else result_file.stem

keep_models = args.models.split(",") if args.models else None
keep_prompts = args.prompts.split(",") if args.prompts else None
results = [r for r in data['results']
           if (keep_models is None or r['model'] in keep_models)
           and (keep_prompts is None or r.get('prompt') in keep_prompts)]

# models and prompts in report order, prompt None for old reports (before prompt names)
models = [m for m in data['models'] if keep_models is None or m['name'] in keep_models]
prompt_names = [p['name'] for p in data.get('prompts', []) if keep_prompts is None or p['name'] in keep_prompts]
for r in results:
    if r.get('prompt') not in prompt_names:
        prompt_names.append(r.get('prompt'))
if not results:
    sys.stderr.write("No result matches the selected model(s) / prompt(s).\n")
    sys.exit(1)
starts = sorted(r['start_time'] for r in results if r.get('start_time'))

print_table("Run {}".format(result_id), ["Item", "Value"], [
    ["Started", starts[0] if starts else "-"],
    ["Files", len(data['files'])],
    ["Prompts", len(prompt_names)],
    ["Models", len(models)],
    ["Iterations", max((r.get('iteration', 1) for r in results), default = 0)],
    ["Results", len(results)],
    ["OK", sum(1 for r in results if r['status'] == 'ok')],
    ["Errors", sum(1 for r in results if r['status'] == 'error')],
    ["Timeouts", sum(1 for r in results if r['status'] == 'timeout')],
])

rows = []
for model in models:
    mres = [r for r in results if r['model'] == model['name']]
    mean, median, longest = time_stats(mres)
    vram = max((r['vram_usage'] for r in mres if r.get('vram_usage')), default = None)
    ok = [r for r in mres if r['status'] == 'ok']
    rows.append([model['name'], fmt_size(model.get('size')), fmt_size(vram),
                 fmt_time(model.get('load_time_spent')), fmt_time(model.get('run_time_spent')),
                 len(mres), len(ok), sum(1 for r in mres if r['status'] == 'error'),
                 sum(1 for r in mres if r['status'] == 'timeout'),
                 fmt_time(mean), fmt_time(median), fmt_time(longest),
                 round(statistics.mean(answer_length(r.get('model_response')) for r in ok)) if ok else "-"])
print_table("Models", ["Model", "Size", "VRAM (max)", "Load (s)", "Run (s)", "Results", "OK", "Errors", "Timeouts",
                       "Mean (s)", "Median (s)", "Max (s)", "Answer (chars)"], rows)

rows = []
for prompt in prompt_names:
    row = [prompt or "(no prompt)"]
    for model in models:
        pres = [r for r in results if r['model'] == model['name'] and r.get('prompt') == prompt]
        if not pres:
            row.append("-")
            continue
        mean = time_stats(pres)[0]
        row.append("{}/{} {}".format(sum(1 for r in pres if r['status'] == 'ok'), len(pres),
                                     "-" if mean is None else fmt_time(mean) + "s"))
    rows.append(row)
print_table("Results and mean time per image, by prompt (valid results only)", ["Prompt"] + [m['name'] for m in models], rows)

if args.errors:
    rows = [[r['model'], r['file'], r.get('prompt') or "-", r.get('iteration', 1), r['status'],
             fmt_time(r.get('image_time_spent')), (r.get('error_message') or "").replace("\n", " ")[:120]]
            for r in results if r['status'] != 'ok']
    if rows:
        print_table("Failed results", ["Model", "File", "Prompt", "Iteration", "Status", "Time (s)", "Error"], rows)
    else:
        print("No failed results.\n")
