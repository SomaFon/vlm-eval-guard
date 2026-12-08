# vlm-eval-guard

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Compare scored prediction logs from two model runs on CPU. Review paired score changes, bootstrap uncertainty by image or document, and inspect the IDs that improved or regressed. Add a rerun of the baseline to see which changes also occurred without a change of weights.

## Install and run

```bash
python -m pip install .
vlm-eval-guard audit examples/gui_binary_audit/base.jsonl examples/gui_binary_audit/cand.jsonl --out gui.md --json-out gui.json
```

```bash
vlm-eval-guard audit examples/chart_partial_audit/base.jsonl examples/chart_partial_audit/cand.jsonl --repeat examples/chart_partial_audit/base_rerun.jsonl --cal-ids examples/chart_partial_audit/cal_ids.txt --out chart.md --json-out chart.json
```

Python 3.10 or later. Runtime dependencies are NumPy and scikit-learn. The default output is Markdown on stdout. `--json-out` writes a structured summary of the same audit. `--seed 42`, `--n-boot 5000`, and `--top-k 15` are defaults. `--train-manifest` enables exact overlap checks.

## Input

Supply one UTF-8 JSON object per line. A scored row can be as short as `{"id":"item-42","score":1}`. Use the same IDs and grading policy across all runs.

```json
{"id":"item-42","group_id":"image-7","score":0.5,"truncated":false,"repeat_stopped":false,"gen_tokens":42,"is_unanswerable":false,"refused":false,"refusal_score":-0.4,"meta":{"model":"v1","prompt":"short","grader":"v2","batch_config":{"size":8}}}
```

| Field | Contract |
|---|---|
| `id`, `score` | Required. ID is a string or integer. `42` and `"42"` refer to the same item. Score is finite and in `[0,1]`. |
| `group_id` | Independent sampling unit such as an image, document, or video. Falls back to `id`. |
| `raw_text` | Optional output string. Exact string changes use rows where both runs supply it. |
| `truncated`, `repeat_stopped`, `gen_tokens` | Observed generation outcomes from your engine. Each metric reports coverage for the field it uses. |
| `is_unanswerable`, `refused`, `refusal_score` | Gold label, actual refusal decision, and continuous refusal score. Higher score means stronger evidence for refusing. |
| `meta` | Dictionary of settings you want audited, such as model, prompt, grader, and batch configuration. Its values appear in the report. Use version names and hashes for settings you want to keep private. |
| `sha256` | Optional explicit input digest. A 64-character hexadecimal group ID also participates in exact digest matching. |

`--train-manifest` takes JSONL with `group_id`, `id` or `sha256`. `--cal-ids` takes one aligned item ID per line. Bootstrap groups can be provided for any task, including 0/1 click accuracy and fractional credit.

## Reading the report

1. **Check alignment first.** The report lists missing IDs per file, duplicate IDs and conflicting group IDs, labels or digests. All metrics use the common unambiguous intersection across supplied runs. Variables recorded in `meta` are listed for comparison. Exit code 2 indicates invalid input or zero eligible pairs. Reports are still written for a valid input with zero eligible pairs.
2. **Check the paired changes.** The bootstrap samples whole groups with replacement and recomputes an item-weighted mean difference. A score change includes any difference in partial credit. A rescue specifically moves an item from below 1 to 1. A regression moves it from 1 to below 1.
3. **Compare the rerun.** Overlap IDs changed score in both comparisons against the base run. A single rerun gives one observation of variability.
4. **Read refusal metrics with their denominators.** Actual TPR and FPR use rows with both decision and label. AUROC and average precision use rows with both score and label. A class missing from a metric's input yields `n/a` when required by the metric. With `--cal-ids`, each run gets a threshold using scored calibration negatives and a default target FPR ceiling of 5% (`--target-fpr`). Ties are kept together by a strict `>` rule. All rows sharing a calibration group are excluded from test. Reported test FPR and TPR use that fixed threshold and can differ from their calibration values.
5. **Check exact overlap.** Shared identifiers and SHA-256 digests are counted separately. This check covers exact matches only. Re-encoded images and near duplicates require a separate method.

An illustrative score transition from `0.25` to `0.75` increases the improved count and leaves the rescue count unchanged. A transition from `0.75` to `1` increases both. The [chart report](examples/chart_partial_audit/report.md) and [GUI report](examples/gui_binary_audit/report.md) show the complete output.

In the JSON summary, metadata differences that affect every aligned item include `count`, `all_aligned: true`, and up to `--top-k` example IDs in `sample_ids`. Differences affecting a subset list the affected `ids`.

| Chart example | Items | Δ percentage points [95% CI] | Rescued / regressed | Text changes |
|---|---:|---:|---:|---:|
| Candidate vs. base | 500 | +3.35 [+1.31, +5.52] | 28 / 5 | 165 |
| Base rerun vs. base | 500 | +1.11 [−0.20, +2.46] | 9 / 2 | 54 |

## Where the tool came from

- In a historical 500-item audit, the same model weights were evaluated in two batch layouts. Exactly 54 extracted answer strings changed, and the official score moved by 1.11 percentage points. The chart example preserves those counts using opaque equality codes in place of answer strings.
- In a separate 100-item paired study, the candidate rescued eight items and regressed nine, with an official score change of −0.33 percentage points.
- On a separate full 1,948-item refusal evaluation, AUROC for the full refusal phrase score was 0.837 for the frozen model and 0.827 for either adapter seed. The operating point on held-out data needs its own FPR and TPR.

The chart fixture contains numerical scores, renamed IDs and opaque answer equality codes. Its refusal scores come from separate scoring passes and are reused for the baseline and its rerun. The GUI fixture is synthetic and each item represents a click graded as correct or incorrect.

## Development

```bash
python -m pip install ".[dev]"
ruff check .
python -m pytest -q
```

MIT licensed.
