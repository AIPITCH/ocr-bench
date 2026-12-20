#!/bin/bash

last_result=$(find run_results/ -type f -name '*.json' | sort -n | tail -n 1)

./compare.py evaluate -f "${last_result}" -g ground_truth/ -o eval_results/
