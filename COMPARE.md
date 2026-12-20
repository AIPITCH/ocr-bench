# Comparison with a ground truth (`compare.py`)

`compare.py` takes one or more run reports written by `run.py`
(`run_results/<ts>_run_results.json`) and a ground truth (see
[GROUND_TRUTH.md](GROUND_TRUTH.md)), scores every model answer against the
reference written for the same image and prompt, and writes a comparison
report.

## Installation

The `embeddinggemma2`, `bertscore` and `spice` metrics use the
`embeddinggemma2`, `bertscore` and `spice` modules of ocr_hub, which have their
own environments (`ocr_hub/models/embeddinggemma2`, `ocr_hub/models/bertscore`,
`ocr_hub/models/spice`, created by `make setup_ocr_hub`). The `bertscore` and
`spice` modules have the ocr_hub `comparison` capability: they are only usable
by `compare.py` (`run.py` does not offer them).

ocr_hub must be running during `evaluate` (`make start_ocr_hub`, see
[EVAL.md](EVAL.md)); its URL is the `hub_url` option of each metric (default
`http://127.0.0.1:8080`, e.g.  `-s embeddinggemma2.hub_url=http://host:8080`.
The model id / type, device, dtype and the other load-time settings are options
of the hub modules (`ocr_hub/llama-swap/models.d/*.yaml`).
Other metrics are available in `ocr_eval/plugins` (e.g. `--plugin
ocr_eval/plugins/cer_metric.py -M cer`).

The first run after ocr_hub start downloading required models from Hugging Face

## Usage

```bash
# Create ground-truth skeletons (one YAML per image), pre-filled with a model's answers as drafts:
./compare.py init-gt -f run_results/1764686400_run_results.json -o ground_truth/ --from-model glm-ocr:latest

# Check the references and remove the "draft: true" markers:
./compare.py validate-gt -g ground_truth/ -f run_results/1764686400_run_results.json --accept-drafts

# Or take a model's answers as the ground truth:
./compare.py report-to-gt -f run_results/1764686400_run_results.json -o ground_truth/ --model glm-ocr:latest

# Create a comparison report
./compare.py evaluate -f run_results/1764686400_run_results.json -g ground_truth/ -o eval_results/

# Merge a later run into that comparison
./compare.py evaluate -f run_results/1764686500_run_results.json -g ground_truth/ \
    --target eval_results/1764686400_comparison.json --add-new --update-existing
```

`evaluate` options:

| Option | Effect |
|---|---|
| `-f A.json [B.json ...]` | one or more run reports (results of the same model are pooled) |
| `-g DIR_OR_FILE ...` | ground truth |
| `-d`, `--dry-run` | generate reproducible mock scores without running metrics or contacting the hub; default stem: `<run ids>_comparison_dry_run` |
| `-o DIR`, `-n STEM` | output directory (default `eval_results/`) and file stem (default `<run ids>_comparison`) |
| `--target FILE.json` | update an existing comparison and regenerate its Markdown, HTML and CSV files; use one source run and omit `-o` and `-n` |
| `--add-new` | add only samples missing from the target |
| `--update-existing` | replace only matching samples in the target |
| `-M NAME` (repeatable) | metrics to run, in order; default `embeddinggemma2`, `embeddinggemma2_facts`, `bertscore`, `spice` |
| `-c compare_metrics.yml` | metric options and text normalisation (see the commented file) |
| `-s METRIC.OPTION=VALUE` | override one option, e.g. `-s bertscore.idf=true` |
| `--plugin FILE.py\|module` | load extra metrics |
| `--models`, `--prompts`, `--files` | comma-separated filters |
| `--failures empty\|skip` | error/timeout results scored as empty answers (default, so failing is penalised) or left out |
| `--include-drafts` | also use references still marked `draft: true` |
| `--ignore-hash` | keep references whose image sha256 changed |
| `--force` | run despite ground-truth validation errors |

With `--target`, use either merge flag or both. Samples match by model, prompt,
file and iteration, not run ID. An update with multiple matches is rejected.
Use the same ground truth, metrics and scoring settings as the target.
Filters apply to the source only. Skipped results never replace existing scores.
The evaluator recomputes summaries and ranks from the merged samples, keeps
the target's skipped counts, and reports evaluation time for the latest operation.

Before scoring, the evaluator checks for duplicate tasks within each source
run, ambiguous target matches and incompatible scoring options. Checks apply
to eligible samples after filtering. Diagnostics include model, prompt, file,
iteration and task IDs (result indexes if IDs are missing). Matching tasks
from separate runs can still be pooled in a new comparison.

Results whose references are all still `draft: true` are not evaluated: they
are counted in the "Draft only" column of the coverage table and listed (image
and prompt) in a warning. When nothing is left to evaluate, `evaluate` says how
many results had no ground truth, draft references only or a changed image.

### Ground-truth validation

`validate-gt` options:

| Option | Effect |
|---|---|
| `-g DIR_OR_FILE ...` | ground truth to check |
| `-f A.json ...` | also check it against run reports (images, prompts, sha256) |
| `--accept-drafts` | once the references are reviewed: remove their `draft: true` lines (and the init-gt header about them) from the files, if the ground truth is valid. Comments and layout are kept; a file is left untouched (with a warning) if the edit would change anything else |

Other commands: `list-metrics` (with options and defaults), `list-formats`.

### Converting a run report to a ground truth

`report-to-gt` turns the answers of one model of a run report into a ground
truth, ready to be used by `evaluate` (for example the run of a trusted
reference model, or a report whose answers were corrected by hand):

```bash
./compare.py report-to-gt -f run_results/1764686400_run_results.json -o ground_truth/ --model glm-ocr:latest
```

| Option | Effect |
|---|---|
| `-f A.json` | the run report to convert |
| `-o DIR_OR_FILE` | directory (one `<image>.gt.yml` per image + `_prompt_specs.yml`) or a single `.yml` file |
| `--model NAME` | model whose answers become the references; optional when the run holds a single model |
| `--iteration N` | iteration to take (default: the first successful one) |
| `--draft` | mark the references `draft: true`, to be reviewed before use |
| `--prompts`, `--files` | comma-separated filters |
| `--update-existing` | replace changed references only for existing image/prompt pairs |
| `--add-new` | add missing image/prompt pairs and any new prompt specifications |
| `--force` | overwrite existing files |

Each answer is parsed with the format of its prompt and written in the
reference schema of that format (items with their valid boxes, fact lines).
Answers that do not follow the format (reported as warnings) are kept as plain
text; failed runs (error/timeout) give no reference. Image and prompt sha256
are copied from the report, and the result is validated (exit code 1 on
errors). It differs from `init-gt --from-model`, which always writes drafts
and also creates empty skeletons for missing answers.

### Updating references

Use either flag or both. For example, to refresh only one prompt, then add
missing answers from the supplied report:

```bash
./compare.py report-to-gt -f run_results/1797328387_run_results.json -o ground_truth/ --update-existing --prompts image-facts-unstructured
./compare.py report-to-gt -f run_results/1797328387_run_results.json -o ground_truth/ --add-new
```

Both options use the same model, iteration, file and prompt filters as conversion.
Only successful answers are merged. An update replaces the selected reference
(including alternatives or a `same_as` link); use `--draft` to mark it for review.
Missing or failed answers leave old references intact. Neither option can be
combined with `--force`. Without a merge flag, the original overwrite rules apply.

Use the generated directory layout or a single YAML file. Changed YAML files
are re-serialized, so comments and formatting may be lost. Conflicting image
hashes, prompt hashes or formats stop the merge before writing. Give a revised
prompt a new name if its instructions have changed.

## Metrics

### Fact-level scoring

For `image-facts-unstructured` and `image-facts-structured`, the default
ranking is **fact F1**, not whole-answer cosine. Other prompts, including
`image-facts-json`, retain their previous scoring. Plugins are unchanged.

1. Read each nonblank fact line as one unit. Plain sentences stay intact,
   including semicolons and “while”. Structured lines are canonicalized as
   `[CATEGORY] subject | attribute | value` before scoring.
2. Embed distinct facts in batches with `embeddinggemma2_facts`. Repeated
   facts share an embedding but still count as separate predictions.
3. For each answer and reference, take the highest remaining cosine at or
   above the threshold and remove both facts from consideration. Repeat
   until no eligible pair remains. The default threshold is 0.5 after
   rescaling (0.88 raw cosine with baseline 0.76).
4. Precision is matches divided by predicted facts. Recall is matches
   divided by reference facts. F1 is their harmonic mean. Two correct
   predictions out of three reference facts give precision 1, recall 2/3
   and F1 0.8. Repeating one of those predictions lowers precision to 2/3.

When selected, BERTScore and SPICE use the **same matched pairs**. Sum
their nonnegative pair precisions over all predictions and divide by the
number of predictions; do the same for recall over all reference facts.
Unmatched facts contribute zero. Recompute F1 from these two averages.
No matches means zero; two empty fact lists score one. A semantic match
does not guarantee the same number, color or other detail.

`evaluate` always reads `image-facts-unstructured` answers as plain text,
even if the run or ground truth declares `fact_json`. Reference parsing
is unchanged. Only `image-facts-json` expects JSON among the facts prompts.

To check coverage scoring, start the hub. Correct the bundled report's
format in a copy for `report-to-gt`, then evaluate the original report:

```bash
jq '(.prompts[] | select(.name == "image-facts-unstructured") | .format) = "text"' \
    run_results/1797328387_run_results.json > check-run.json
./compare.py report-to-gt -f check-run.json -o check-facts.yml
./compare.py evaluate -f run_results/1797328387_run_results.json -g check-facts.yml \
    -o eval_results/ --prompts image-facts-unstructured,image-facts-structured \
    -M embeddinggemma2_facts -s embeddinggemma2_facts.threshold=0.5
```

For a real benchmark use independently reviewed references, not the run
being measured. When a file appears more than once, `report-to-gt` uses
the first successful answer by default, while evaluation scores every answer.

For these two prompts, selecting `embeddinggemma2` alone also uses the
fact matcher. Selecting only BERTScore or SPICE adds the matcher automatically.
Select `embeddinggemma2_facts` explicitly to tune its options. In mixed
reports the whole-answer cosine column is blank for these two prompts.
Use `sum_eval.py -f <comparison.json> -a` to see precision and recall too.

### Metric reference

| Metric | Measures | Values | Notes |
|---|---|---|---|
| `embeddinggemma2` | overall semantic similarity | `cosine` | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Gemma 4 based, 768-d, 8K-token context, 100+ languages). Both texts embedded with the symmetric `STS` prompt (`task: sentence similarity \| query: `), mean pooled and L2-normalised; cosine of the two. Computed by ocr_hub's `embeddinggemma2` module (`/v1/embeddings`). Robust to wording/layout, lenient on missing details. Raw cosines are anisotropic: unrelated texts still get 0.73 to 0.78 on average (a garbage answer such as `***` gets 0.68 against a page description), so the cosine is rescaled by default like BERTScore's baseline: `(cosine - baseline) / (1 - baseline)`, unrelated texts about 0 (can go below), identical texts 1. `baseline: 0.76` is the mean cosine between the ground-truth references of different images of the same prompt (this repository's ground truth, 6 prompts, about 100 images each; STS prompt, 768 dims): re-measure it when changing the model, `prompt_name` or `truncate_dim`. `rescale_with_baseline: false` gives the raw cosine. |
| `embeddinggemma2_facts` | scene-level semantic precision / recall | `f1` (primary), `precision`, `recall` | A single cosine can hide missing information. Both texts are split into facts, every fact is embedded (same hub module, prompt and baseline as `embeddinggemma2`), and predicted facts are matched one-to-one, greedily by similarity, to ground-truth facts; a pair matches when its rescaled cosine is at least `threshold` (default 0.5). Precision: matched / predicted facts (is what the model said in the reference?). Recall: matched / ground-truth facts (is the scene covered?). Facts are the lines of `fact_lines` / `fact_json` answers and references; free text is split (regex `split`) at line breaks, sentence ends (not after `Dr.`, `г.`...), `;` and `while` / `whereas`, list markers, heading marks and numbering removed. Example: GT facts `two pedestrians`, `crossing street`, `white bus waiting`, prediction `people crossing road`: precision 1.0, recall 0.33, F1 0.5 (`people crossing road` scores 0.83 against `crossing street`, unrelated facts 0.3 or less). A wrong count or color (`three pedestrians`, `black bus waiting`) still matches (about 0.75): it measures coverage, not attribute exactness (raise `threshold` to be stricter). Rule-based split, no parser: one free-text sentence holding several facts stays one fact. An answer without any fact (`***`) scores 0. |
| `bertscore` | token-level semantic alignment | `f1` (primary), `precision`, `recall` | Greedy matching of contextual token embeddings ([Zhang et al. 2020](https://github.com/Tiiiger/bert_score)). Precision: is what the model wrote in the reference (hallucinations lower it). Recall: is the reference covered (omissions lower it). Default encoder `xlm-roberta-large` layer 17 (multilingual). Same numbers as `bert_score` on texts up to 512 tokens; longer pages use sliding windows instead of being truncated (`long_text: truncate` gives the original behaviour). Raw scores are compressed near the top (bert_score's baseline for unrelated sentences is 0.83 to 0.85 F1 with this encoder; a garbage answer such as `***` gets about 0.73 against a page), so they are rescaled by default with bert_score's baseline (`rescale_with_baseline: true`, `lang: en`; the other shipped languages are within 0.03, there is none for Russian): `(score - baseline) / (1 - baseline)`, unrelated texts about 0 (can go below), identical texts 1. Optional `idf`. Computed by ocr_hub's `bertscore` module (`/v1/compare`); the encoder (`model_type`, `num_layers`) is set in `ocr_hub/llama-swap/models.d/bertscore.yaml`. |
| `spice` | objects, attributes and relations | `f1` (primary), `precision`, `recall` | [SPICE](https://github.com/peteanderson80/SPICE) (Anderson et al. 2016): both texts are parsed into scene graphs, i.e. semantic tuples (`(car)`, `(car, red)`, `(car, park in, street)`), and the tuples are matched (same lemma or WordNet synonym). Precision: share of the tuples of the answer found in the reference. Recall: matched tuples over the tuples of the reference. Python port of the Java original, with spaCy (`en_core_web_lg`) instead of Stanford CoreNLP and NLTK's WordNet instead of Meteor's: close to, not identical to, the original scores (Pearson 0.95 on SPICE's own 1000-caption test set). Designed for English captions: it ignores word order and most numbers, and on other languages only lemmas can match. `synsets: false` matches exact lemmas only (`-noSynsets`), `subset` scores only `object`, `attribute`, `relation`, `color`, `count` or `size` tuples (`-subset`; 0 when the reference has none). Not run by default. Computed by ocr_hub's `spice` module (`/v1/compare`); the spaCy model is set in `ocr_hub/llama-swap/models.d/spice.yaml`. |

All metrics see the canonical text of the answer and of the reference (see
output formats in GROUND_TRUTH.md) after normalisation (NFC, trimming,
removal of a Markdown fence wrapping the whole answer; configurable).

Edge cases: an empty answer, or a failed run with `--failures empty`, scores 0
(both texts empty scores 1); with the default baseline rescaling of
`embeddinggemma2` and `bertscore`, 0 is also the level of an unrelated answer
(garbage answers can score below 0). With several references, the best one per metric
counts (its index is recorded in `best_reference`).

## Comparison report

The Markdown and HTML headers show ground-truth file, image and entry counts.
When known, the header also names the ground-truth model(s) and explains the
GT marker. HTML uses violet model labels in rankings, per-image column headers,
sample details and resource tables. Markdown uses **GT**. Score colors, ranks
and CSV values are unchanged.

The evaluator reads `reference_model` from the ground-truth entries and stores
the names in `inputs.ground_truth.reference_models`.

GPU configuration lists only the evaluation machine's GPU devices (optional
nvidia-smi). Run GPU metadata remains in the JSON inputs.

```bash
./compare.py evaluate -d -f run_results/1797356830_run_results.json -g ground_truth/
```

`evaluate --dry-run` uses the normal input validation, filtering and aggregation
but substitutes mock metric values. The HTML and Markdown headers, JSON
`settings.dry_run` and CSV sample notes identify the preview. Rankings are
illustrative only. This is independent of `run.py --dry-run`, which mocks OCR
responses, not metric values.

Model resource statistics cover the complete OCR run for each selected model,
including failed tasks and results outside the evaluation filters. VRAM is
the maximum reported model allocation, not a measured peak. Load and execution
are separate wall times. Per-task timings can overlap across workers.
Evaluator elapsed time includes scoring and aggregation, not report rendering.
Peak RSS covers the evaluator process, not the hub or GPU.

HTML uses the same red-to-green scale for prompt scores, coverage and
success rates. For memory and time, lower values are greener within each
column (within each prompt for average time). Missing or constant resource
measurements have no comparative shading.

SPICE sends at most 128 distinct nonempty pairs per request by default.
Use `-s spice.batch_size=64` to lower this limit. Restart the SPICE backend
after updating to activate iterative conjunction traversal. On HTTP 413 or
HTTP 500 with a recursion error, the client halves the affected request
until it succeeds or isolates one pair. Unscorable comparisons are flagged
and excluded, never replaced with zero. For fact prompts, one unavailable
matched fact invalidates that reference's SPICE score. Other references and
metrics remain eligible. Other HTTP failures still surface as errors.

Four files in the output directory:

- `<stem>.md`: human summary. Metric settings, coverage, warnings, then, for
  every prompt (in `prompts.yml` order), a ranking of the models with mean ± std
  across images of every metric value, run success rate, format compliance
  (`Format OK`: valid JSON / fact lines for structured prompts) and average time
  per image, followed by a per-image matrix (± = spread over iterations,
  ⚠ = a failed iteration).
- `<stem>.html`: a standalone light/dark report that works offline. Use the
  sidebar (the **Contents** menu on small screens) to jump to a prompt,
  metric definitions or resource measurements. Each ranking shows primary
  scores by default. Check **Show secondary scores** for the other values.
  Select a model name or an image under **Scores by image** to inspect its
  samples. Filter by model or status, or search filenames, answer previews
  and notes. Sorting a column applies to the whole filtered set, displayed
  25 samples at a time. **Clear filters** restores all samples for the prompt.
- `<stem>.json`: everything, for further processing: inputs (run paths and hashes,
  ground-truth counts and hash), resources, settings, metric descriptions with resolved
  configuration, counts, warnings, `summary` (per prompt and model), `per_file`
  (per prompt, model and image, aggregated over iterations), and `samples`
  (one per run result: scores, chosen reference, parsing notes, answer preview).
- `<stem>_samples.csv`: one row per run result and one column per metric value.

Aggregation: iterations are averaged per image first, then images are averaged
per (prompt, model), so every image weighs the same whatever the number of
iterations. Ranks are displayed per prompt using the first applicable metric's primary value
(and stored for every metric in the JSON).

## Adding a metric

A metric is a class registered in `ocr_eval.metrics`:

```python
from ocr_eval.metrics import Metric, register_metric

@register_metric
class MyMetric(Metric):
    name = "my_metric"                 # -M my_metric, key in configs and reports
    label = "MyMetric"
    description = "what it measures"
    primary = "score"                  # used for ranking / best reference
    values = ("score", "detail")       # every value returned per pair
    higher_is_better = True
    value_range = (0.0, 1.0)
    formats = None                     # or e.g. ("bbox_items",) to restrict to some prompts
    text_only = True                   # False if you read pair.candidate.data / pair.reference.data
    default_config = {"model_id": "org/model", "device": "auto"}   # options accepted from configs

    def setup(self):                   # load models once, lazily (only if something must be scored)
        ...

    def compute(self, pairs):          # pairs: list[Pair] -> list of {value: float}
        return [{"score": ..., "detail": ...} for p in pairs]

    def teardown(self):                # free memory before the next metric
        ...
```

Each `Pair` gives `candidate_text` / `reference_text` (normalised canonical
text), `candidate` / `reference` (`Parsed` objects with `.data`: items with
boxes, fact dicts...) and `meta` (model, file, prompt, format, iteration,
run id). Degenerate pairs (empty texts) never reach `compute()`; override
`empty_values()` to change that.

Then either:

- put it in a file and pass `--plugin path/to/file.py` (see
  `ocr_eval/plugins/cer_metric.py`, a CER/WER metric):
  `./compare.py evaluate ... --plugin ocr_eval/plugins/cer_metric.py -M embeddinggemma2 -M bertscore -M cer`
- add it to `ocr_eval/metrics/` and import it in `ocr_eval/metrics/__init__.py`
  (and in `DEFAULT_METRICS` to run it by default),
- or ship it in a package exposing an entry point in group `ocr_eval.metrics`.

Nothing else changes: reports get new columns automatically.

## Adding a prompt or an output format

- New prompt returning free text: nothing to do, write references under its name.
- New prompt returning one of the existing structures: add `format: <name>` to
  it in `prompts.yml`.
- New structure: subclass `ocr_eval.formats.OutputFormat` (`parse_response`,
  `parse_reference`, `validate_reference`, `skeleton`) and decorate it with
  `@register_format`.

## Code layout

```
compare.py              command line entry point
compare_metrics.yml     commented metric / normalisation configuration
ocr_eval/
  report.py             run report loader
  groundtruth.py        ground-truth format, loading, validation, integrity checks
  formats.py            output formats (text, bbox_items, fact_lines, fact_json)
  textutil.py           JSON recovery, normalisation
  metrics/base.py       Metric / Pair API
  metrics/__init__.py   registry, plugin loading
  metrics/embeddinggemma2.py, metrics/bertscore.py, metrics/spice.py
                        (embeddinggemma2.py also holds embeddinggemma2_facts)
                        (clients of ocr_hub's embeddinggemma2, bertscore and spice modules)
  engine.py             pairing, scoring (deduplicated), aggregation
  render.py             JSON / Markdown / HTML / CSV
  cli.py                sub-commands
```
