all: run

clean: clean_setup

run:
	@./run.py

dry_run:
	@./run.py -d

install: install_llama-swap setup_ocr-hub

install_llama-swap:
	@wget https://github.com/mostlygeek/llama-swap/releases/download/v278/llama-swap_278_linux_amd64.tar.gz -O ocr-hub/llama-swap_278_linux_amd64.tar.gz
	@tar xvzf ocr-hub/llama-swap_278_linux_amd64.tar.gz -C ocr-hub/llama-swap llama-swap

setup_ocr-hub:
	@cd ocr-hub; ./setup.sh

start_ocr-hub:
	@cd ocr-hub; ./start.sh

clean_ocr-hub:
	@rm -f ocr-hub/models/*/uv.lock
	@rm -Rf ocr-hub/models/*/.venv
	@rm -Rf ocr-hub/models/*/__pycache__
	@rm -Rf ocr-hub/core/src/ocrserve/__pycache__

clean_llama-swap:
	@rm -f ocr-hub/llama-swap/llama-swap
	@rm -f ocr-hub/llama-swap*gz

clean_setup: clean_ocr-hub clean_llama-swap

clean_samples:
	@rm -f samples/*.pdf-*png

clean_run_results:
	@rm -f run_results/*

.PHONY: run dry-run install_llama-swap setup_ocr-hub start_ocr-hub clean_llama-swap clean_ocr-hub clean-samples clean-run-results
