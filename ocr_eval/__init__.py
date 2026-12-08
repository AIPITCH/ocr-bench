"""ocr_eval: compare ocr-bench run reports against a ground truth.

Package layout
  report.py       load ocr-bench ``<ts>_run_results.json`` files
  formats.py      per-prompt output formats (how a model answer / a ground truth
                  entry is parsed and turned into comparable text)
  groundtruth.py  ground-truth file format (YAML), loading and validation
  metrics/        metric plugin system + built-in metrics
  engine.py       pairs results with ground truth, runs metrics, aggregates
  render.py       JSON / Markdown / CSV comparison reports
  cli.py          command line (``./compare.py``)
"""

__version__ = "1.1.0"
