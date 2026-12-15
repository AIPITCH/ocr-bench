#!/bin/bash

last_eval=$(find eval_results/ -type f -iname "*json" | sort -n | tail -n 1)

./sum_eval.py -f ${last_eval}

