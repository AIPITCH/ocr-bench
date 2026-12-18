"""Render the Quarto book and copy the original report files into it."""

import os
import shutil
import subprocess
from html import escape
from pathlib import Path
from urllib.parse import quote


DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
OUTPUT = DOCS / "_book"
COLLECTIONS = {
    "eval_results": "Evaluation reports",
    "run_results": "Benchmark runs",
}
FORMATS = {".html": "HTML", ".md": "Markdown", ".json": "JSON", ".csv": "CSV"}


def tracked_reports():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *COLLECTIONS], cwd=REPO
    )
    return sorted({Path(os.fsdecode(path)) for path in paths.split(b"\0") if path})


def write_index(reports):
    lines = []
    for folder, title in COLLECTIONS.items():
        lines.extend([f"## {title}", ""])
        entries = [report for report in reports if report.parts[0] == folder]
        if entries:
            # Raw links preserve the original Markdown downloads through Quarto.
            lines.append("<ul>")
            for report in entries:
                label = escape(report.relative_to(folder).as_posix())
                url = quote(report.as_posix())
                file_type = FORMATS.get(report.suffix.lower(), "Download")
                lines.append(f'<li><a href="{url}">{label}</a> ({file_type})</li>')
            lines.append("</ul>")
        else:
            lines.append("No reports have been committed yet.")
        lines.append("")
    (DOCS / "_results-index.qmd").write_text("\n".join(lines), encoding="utf-8")


def copy_reports(reports):
    for report in reports:
        source = REPO / report
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Expected a regular report file: {report}")
        target = OUTPUT / report
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


if __name__ == "__main__":
    reports = tracked_reports()
    write_index(reports)
    subprocess.run(["quarto", "render", str(DOCS)], cwd=REPO, check=True)
    copy_reports(reports)
