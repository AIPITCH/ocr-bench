all: run

run:
	@./run.py

dry_run:
	@./run.py -d

clean_samples:
	@rm -f samples/*.pdf-*png

clean_run_results:
	@rm -f run_results/*

.PHONY: run dry-run clean-samples clean-run-results
