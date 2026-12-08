"""Metric plugin: Character / Word Error Rate.

    ./compare.py evaluate -f run.json -g ground_truth/ \
        --plugin ocr_eval/plugins/cer_metric.py -M embeddinggemma2 -M bertscore -M spice -M cer

It also shows a lower-is-better metric, restricted to transcription formats.
"""

from ocr_eval.metrics import Metric, register_metric


def levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@register_metric
class ErrorRate(Metric):
    name = "cer"
    label = "CER"
    description = "Character error rate (edit distance / reference length); WER on words"
    primary = "cer"
    values = ("cer", "wer")
    higher_is_better = False
    value_range = (0.0, 1.0)          # can exceed 1 with very long answers; informative only
    formats = ("text", "bbox_items")  # transcription prompts only
    default_config = {"ignore_case": False}

    def compute(self, pairs):
        out = []
        for p in pairs:
            c, r = p.candidate_text, p.reference_text
            if self.config["ignore_case"]:
                c, r = c.lower(), r.lower()
            out.append({"cer": levenshtein(c, r) / max(1, len(r)),
                        "wer": levenshtein(c.split(), r.split()) / max(1, len(r.split()))})
        return out
