# Ground-truth format (schema v1)

Ground truth is written in YAML and is keyed by **image file name**, then by
**prompt name** (the `name` of a prompt in `prompts.yml`, as stored in each run
result). A reference is only ever compared with answers produced by the same
prompt on the same image.

## Files and layout

- `-g` accepts one or more files and/or directories; every `*.yml`, `*.yaml`
  and `*.json` file below a directory is loaded and merged.
- Recommended layout: one file per image (`<image>.gt.yml`) plus one
  `_prompt_specs.yml`. `./compare.py init-gt` creates exactly that.
- A file either has an `images:` list, or describes a single image at the top
  level (`file`, `sha256`, `prompts`).
- The same (image, prompt) pair defined twice is an error.

```yaml
schema_version: 1                 # required for future migrations (default 1)

prompt_specs:                     # optional, see "Binding prompts to formats"
  plain-text-ocr:
    format: text
    prompt_sha256: d511198e...    # sha256 of the prompt text the references were written for

images:                           # or a single image at the top level
  - file: facture_2026-0042.png   # = "filename" in the run report
    sha256: 4f9a5c0d...           # optional, = "filehash" in the run report
    language: fr                  # optional, informative (available to metrics)
    notes: free text              # optional
    tags: [invoice, scan]         # optional
    prompts:
      <prompt name>: <entry>
```

## Integrity checks

- `sha256` (image): if it differs from the run report's `filehash`, the image
  changed since the ground truth was written; its references are **ignored**
  (warning). `--ignore-hash` overrides this.
- `prompt_sha256`: sha256 of the UTF-8 prompt text. If a run used a different
  text for that prompt name, a warning is emitted (scores are still computed).
  `init-gt` fills it in from the run report.

## Entries

An entry is one of:

- a **mapping** (one reference),
- a **list** of mappings or strings (several acceptable references: every
  answer is scored against each of them and, per metric, the best one counts),
- a **string** (shortcut for `{text: ...}`),
- `{same_as: <other prompt>}`: reuse another prompt's reference for this image
  (for example `empty: {same_as: plain-text-ocr}`, or
  `image-facts-json: {same_as: image-facts}`). Chains are allowed, loops are errors.

Keys every reference may have:

| Key | Meaning |
|---|---|
| `draft: true` | not checked by a human yet: ignored by `evaluate` unless `--include-drafts` (`validate-gt --accept-drafts` removes the markers) |
| `format` | override the prompt's format for this reference (e.g. plain `text` for a JSON prompt) |
| `language`, `notes` | informative |
| `reference_model` | exact name of the model that supplied this answer, used for report labels |

The other keys depend on the output format of the prompt.

## Setting the reference model

Use the exact model name from the run report. Select only files whose unlabelled
answers came from that model. Preview the changes, then apply them in place:

```bash
./convert_gt.py -g ground_truth/ --model ornith-1.5:35b --dry-run
./convert_gt.py -g ground_truth/ --model ornith-1.5:35b
./compare.py validate-gt -g ground_truth/
```

`-g` accepts files or directories (recursive YAML and JSON). The tool fills
missing `reference_model` fields, including individual alternatives, and leaves
named answers and `same_as` links alone. Back up files first: rewriting YAML
normalizes formatting and removes comments. Generate a new evaluation after
conversion because changing the files changes the ground-truth hash.

## Output formats

Each prompt produces a kind of answer. Its **format** says how the model
answer and the reference are parsed, and how both are turned into the
canonical text that the text metrics (EmbeddingGemma2, BERTScore, SPICE) compare.
Structured data (items, facts) is also kept for structure-aware metrics.

### `text`: plain-text-ocr, image-description, empty

| Key | Meaning |
|---|---|
| `text` | the reference text (use a YAML block `\|` to keep line breaks) |
| `text_file` | path of a UTF-8 file holding the text, relative to the YAML file |

Model answer: used as is (non-string JSON answers are re-serialised).

### `bbox_items`: json-bboxes

| Key | Meaning |
|---|---|
| `items` | list of `{text, bbox?, polygon?}` (or plain strings), one per text line, in reading order |
| `text` / `text_file` | alternative when only the transcription is known |

`bbox` is `[x_min, y_min, x_max, y_max]` in the prompt's 0..999 coordinate
system (validated); `polygon` is `[[x, y], ...]`. Boxes are not used by the
current metrics but are validated and kept for future ones (IoU...).

Model answer: `{"items": [...]}` JSON, recovered from Markdown fences or
surrounding text if needed. Canonical text = item texts joined by line breaks.
If no valid JSON is found the raw answer is compared and the result is flagged
`format_ok: false`.

### One fact per line

`image-facts-unstructured` uses `format: text` and a multiline `text: |`
reference with one plain sentence per line. Explicit format declarations
in reports and prompt specs follow the normal precedence rules below.
`image-facts-structured` uses `format: fact_lines` and the `facts` list below.
Both use [fact-level scoring](COMPARE.md#fact-level-scoring).

### `fact_lines` (image-facts, image-facts-structured) and `fact_json` (image-facts-json)

Both share the same reference schema, so one reference can serve both prompts
through `same_as`.

| Key | Meaning |
|---|---|
| `facts` | list of facts, each either a line `"[CATEGORY] subject \| attribute \| value"` or a mapping `{category, subject, attribute, value, certainty?}` |

`category` is one of `type object count position action setting text
watermark data ui style limitation`; `certainty` is `observed` (default),
`estimated` or `uncertain` (the `(estimated)` / `(uncertain)` suffixes of
fact lines). The value of a fact line may span several lines: `init-gt` writes
a `fact_json` value holding line breaks as a YAML block (`- |-`), which is read
back as one fact.

Canonical text, for answers and references of both formats: one
`[CATEGORY] subject | attribute | value[ (estimated|uncertain)]` per line,
surrounding double quotes of values removed. Non-fact lines in an image-facts
answer are ignored (and set `format_ok: false`).

## Binding prompts to formats

For a prompt name, the format is the first one found in:

1. `prompt_specs.<prompt>.format` in the ground truth,
2. the `format` key of the prompt in `prompts.yml` (copied into every run report),
3. the built-in table: `json-bboxes: bbox_items`, `plain-text-ocr: text`,
   `image-description: text`, `image-facts: fact_lines`,
   `image-facts-structured: fact_lines`, `image-facts-unstructured: text`,
   `image-facts-json: fact_json`, `empty: text`,
4. `text`.

So a new prompt only needs a `format:` line in `prompts.yml` (or nothing if it
returns free text) and references under its name.

## Workflow

```bash
# 1. skeletons for every image x prompt of a run, pre-filled with one model's answers
./compare.py init-gt -f run_results/1764686400_run_results.json -o ground_truth/ --from-model glm-ocr:latest
# 2. correct each reference, then delete its "draft: true" line
# 3. check structure (and consistency with a run)
./compare.py validate-gt -g ground_truth/ -f run_results/1764686400_run_results.json
# 2+3. or, once all references are reviewed: check and remove every "draft: true" line at once
./compare.py validate-gt -g ground_truth/ -f run_results/1764686400_run_results.json --accept-drafts
```

`validate-gt` only checks the structure, not the content, so it removes the
markers only when asked. Until then, `evaluate` skips these references and
lists them in a warning ("N result(s) not evaluated: ... still marked 'draft:
true'").

To use the answers of a (trusted) model as the ground truth without a review
step, convert the run report instead (see COMPARE.md):

```bash
./compare.py report-to-gt -f run_results/1764686400_run_results.json -o ground_truth/ --model glm-ocr:latest
```

`report-to-gt` and `init-gt --from-model` record the source model in the
optional `reference_model` field of each model answer.

To merge model answers without replacing whole files, use
`report-to-gt --update-existing` for changed answers and/or `--add-new`
for missing pairs. See [Updating references](COMPARE.md#updating-references).
The image-only option in `run.py` uses the existing `empty` prompt ID.

Without `--from-model`, `init-gt` writes empty references (and
`empty: {same_as: plain-text-ocr}`). Existing files are never overwritten
without `--force`, so it can be re-run when new images are added.
