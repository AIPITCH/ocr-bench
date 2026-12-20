#!/bin/bash

for i in run_results/*.json; do
    [ -f "$i" ] || continue
    ./compare.py report-to-gt -f "$i" -o ground_truth/ --model ornith-1.5:35b --add-new --update-existing
done
