#!/bin/bash

for i in $(ls -1 run_results); do
    ./compare.py report-to-gt -f run_results/$i -o ground_truth/ --model ornith-1.5:35b --add-new --update-existing
done
