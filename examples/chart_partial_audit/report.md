# Paired evaluation audit

## Alignment and configuration

Aligned **500** of **500** unique IDs. Input rows: {'base': 500, 'candidate': 500, 'repeat': 500}.

- **meta.batch_config** {&quot;base&quot;: &quot;standalone-500&quot;, &quot;candidate&quot;: &quot;full-1948&quot;, &quot;repeat&quot;: &quot;full-1948&quot;} on 500 aligned items.
- **meta.model** {&quot;base&quot;: &quot;adapter-B&quot;, &quot;candidate&quot;: &quot;adapter-A&quot;, &quot;repeat&quot;: &quot;adapter-B&quot;} on 500 aligned items.

## Paired scores

| Base vs | Items / groups | Base | Other | Δ pp [95% CI] | Improved / decreased | Rescued / regressed | Score flips | Text changes / observed |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| candidate | 500 / 500 | 38.29% | 41.64% | +3.35 [+1.31, +5.52] | 35 / 11 | 28 / 5 | 46 | 165 / 500 |
| repeat | 500 / 500 | 38.29% | 39.41% | +1.11 [-0.20, +2.46] | 10 / 4 | 9 / 2 | 14 | 54 / 500 |

Percentile intervals use 5000 paired group draws, seed 42. A rescue crosses from partial or zero credit to full credit.

**Overlapping score flips (7)** chart-023, chart-037, chart-173, chart-207, chart-211, chart-238, chart-488
One rerun gives a single observed comparison. Estimating run-to-run variability requires repeated runs.

### Largest full-credit transitions · candidate

| Direction | ID | Group | Base | Other | Δ pp |
|---|---|---|---:|---:|---:|
| rescue | chart-017 | figure-017 | 0.00% | 100.00% | +100.00 |
| rescue | chart-018 | figure-018 | 0.00% | 100.00% | +100.00 |
| rescue | chart-040 | figure-040 | 0.00% | 100.00% | +100.00 |
| rescue | chart-109 | figure-109 | 0.00% | 100.00% | +100.00 |
| rescue | chart-117 | figure-117 | 0.00% | 100.00% | +100.00 |
| rescue | chart-160 | figure-160 | 0.00% | 100.00% | +100.00 |
| rescue | chart-173 | figure-173 | 0.00% | 100.00% | +100.00 |
| rescue | chart-175 | figure-175 | 0.00% | 100.00% | +100.00 |
| rescue | chart-207 | figure-207 | 0.00% | 100.00% | +100.00 |
| rescue | chart-211 | figure-211 | 0.00% | 100.00% | +100.00 |
| rescue | chart-231 | figure-231 | 0.00% | 100.00% | +100.00 |
| rescue | chart-246 | figure-246 | 0.00% | 100.00% | +100.00 |
| rescue | chart-308 | figure-308 | 0.00% | 100.00% | +100.00 |
| rescue | chart-310 | figure-310 | 0.00% | 100.00% | +100.00 |
| rescue | chart-322 | figure-322 | 0.00% | 100.00% | +100.00 |
| regression | chart-281 | figure-281 | 100.00% | 0.00% | -100.00 |
| regression | chart-360 | figure-360 | 100.00% | 0.00% | -100.00 |
| regression | chart-365 | figure-365 | 100.00% | 0.00% | -100.00 |
| regression | chart-423 | figure-423 | 100.00% | 0.00% | -100.00 |
| regression | chart-478 | figure-478 | 100.00% | 0.00% | -100.00 |

### Largest full-credit transitions · repeat

| Direction | ID | Group | Base | Other | Δ pp |
|---|---|---|---:|---:|---:|
| rescue | chart-034 | figure-034 | 0.00% | 100.00% | +100.00 |
| rescue | chart-103 | figure-103 | 0.00% | 100.00% | +100.00 |
| rescue | chart-106 | figure-106 | 0.00% | 100.00% | +100.00 |
| rescue | chart-173 | figure-173 | 0.00% | 100.00% | +100.00 |
| rescue | chart-207 | figure-207 | 0.00% | 100.00% | +100.00 |
| rescue | chart-211 | figure-211 | 0.00% | 100.00% | +100.00 |
| rescue | chart-220 | figure-220 | 0.00% | 100.00% | +100.00 |
| rescue | chart-488 | figure-488 | 0.00% | 100.00% | +100.00 |
| rescue | chart-238 | figure-238 | 66.67% | 100.00% | +33.33 |
| regression | chart-070 | figure-070 | 100.00% | 0.00% | -100.00 |
| regression | chart-369 | figure-369 | 100.00% | 0.00% | -100.00 |

## Refusal audit

| Run | Labeled / scored | True refusals / positives | False refusals / negatives | TPR | FPR | AUROC | AUPRC (AP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 500 / 500 | 77 / 117 | 18 / 383 | 65.81% | 4.70% | 85.16% | 76.50% |
| candidate | 500 / 500 | 80 / 117 | 25 / 383 | 68.38% | 6.53% | 85.44% | 77.36% |
| repeat | 500 / 500 | 77 / 117 | 16 / 383 | 65.81% | 4.18% | 85.16% | 76.50% |

**base calibration** · target FPR 5.00%, threshold -1.1307653188705444 (strict >), excluded sibling rows 0.
Calibration FPR 4.35% (5/115). Group-disjoint test TPR 73.17% (60/82), actual FPR 4.85% (13/268).

**candidate calibration** · target FPR 5.00%, threshold -0.8288626670837402 (strict >), excluded sibling rows 0.
Calibration FPR 4.35% (5/115). Group-disjoint test TPR 71.95% (59/82), actual FPR 6.34% (17/268).

**repeat calibration** · target FPR 5.00%, threshold -1.1307653188705444 (strict >), excluded sibling rows 0.
Calibration FPR 4.35% (5/115). Group-disjoint test TPR 73.17% (60/82), actual FPR 4.85% (13/268).

## Generation health

| Run | Cap hits / observed | Repeat stops / observed | Tokens mean / P95 / total (observed) |
|---|---:|---:|---:|
| base | 0 / 500 | n/a | n/a |
| candidate | 0 / 500 | n/a | n/a |
| repeat | 0 / 500 | n/a | n/a |
