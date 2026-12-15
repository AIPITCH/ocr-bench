#!/usr/bin/env python3
"""Compare ocr-bench run results with a ground truth.

    ./compare.py init-gt     -f run_results/<ts>_run_results.json -o ground_truth/ [--from-model MODEL]
    ./compare.py report-to-gt -f run_results/<ts>_run_results.json -o ground_truth/ [--model MODEL] [--update-existing] [--add-new]
    ./compare.py validate-gt -g ground_truth/ [-f run_results/<ts>_run_results.json]
    ./compare.py evaluate    -f run_results/<ts>_run_results.json -g ground_truth/ -o eval_results/
    ./compare.py list-metrics | list-formats

See COMPARE.md and GROUND_TRUTH.md.
"""

import sys

from ocr_eval.cli import main

if __name__ == "__main__":
    sys.exit(main())
