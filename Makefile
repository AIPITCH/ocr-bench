all: run

clean: clean_setup

run:
	@./run.py

dry_run:
	@./run.py -d

install: setup_ocr_hub

llama_swap_version=283
install_llama-swap:
	@wget https://github.com/mostlygeek/llama-swap/releases/download/v${llama_swap_version}/llama-swap_${llama_swap_version}_linux_amd64.tar.gz -O ocr_hub/llama-swap_${llama_swap_version}_linux_amd64.tar.gz
	@tar xvzf ocr_hub/llama-swap_${llama_swap_version}_linux_amd64.tar.gz -C ocr_hub/llama-swap llama-swap

setup_ocr_hub:
	@cd ocr_hub; ./setup.sh

start_ocr_hub:
	@cd ocr_hub; ./start.sh

clean_ocr_hub:
	@rm -f ocr_hub/models/*/uv.lock
	@rm -Rf ocr_hub/models/*/.venv
	@rm -Rf ocr_hub/models/*/__pycache__
	@rm -Rf ocr_hub/core/src/ocrserve/__pycache__
	@rm -f ocr_hub/llama-swap/llama-swap ocr_hub/llama-swap*.tar.gz
	@rm -Rf ocr_eval/metrics/__pycache__
	@rm -Rf ocr_eval/__pycache__
	@rm -Rf ocr_eval/plugins/__pycache__

clean_llama-swap:
	@rm -f ocr_hub/llama-swap/llama-swap
	@rm -f ocr_hub/llama-swap*gz

clean_setup: clean_ocr_hub clean_llama-swap

clean_samples:
	@rm -f samples/*.pdf-*png

clean_run_results:
	@rm -f run_results/*

clean_eval_results:
	@rm -f eval_results/*

.PHONY: run dry-run install_llama-swap setup_ocr_hub start_ocr_hub clean_llama-swap clean_ocr_hub clean_samples clean_run_results clean_eval_results
