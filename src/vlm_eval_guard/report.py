"""Human-readable view of the same summary produced as JSON."""

import html
import json
import re


def fmt(x):
    return "n/a" if x is None else f"{x:.2%}"


def safe(v):
    return (
        html.escape(str(v))
        .replace("|", "&#124;")
        .replace("`", "&#96;")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def code_span(text):
    fence = "`" * (1 + max(map(len, re.findall(r"`+", text)), default=0))
    if text.startswith(("`", " ")) or text.endswith(("`", " ")):
        text = f" {text} "
    return f"{fence}{text}{fence}"


def markdown(s):
    a = s["alignment"]
    row_counts = ", ".join(f"{name}={count}" for name, count in a["rows"].items())
    lines = [
        "# Paired evaluation audit",
        "",
        "## Alignment and configuration",
        "",
        f"Aligned **{a['aligned']}** of **{a['union']}** unique IDs. Input rows: {code_span(row_counts)}.",
        "",
    ]
    for key in ("duplicates", "missing", "group_conflicts", "label_conflicts", "sha256_conflicts"):
        value = a[key]
        if value and (not isinstance(value, dict) or any(value.values())):
            lines.append(
                f"- **{key}** {safe(json.dumps(value, ensure_ascii=False, sort_keys=True))}"
            )
    for record in a["meta_differences"]:
        values = json.dumps(record["values"], ensure_ascii=False, sort_keys=True)
        count = record["count"] if "count" in record else len(record["ids"])
        lines.append(
            f"- **meta.{safe(record['field'])}** {code_span(values)} on {count} aligned items."
        )
    if len(lines) == 6:
        lines.append("No alignment or metadata differences were found.")
    if not a["aligned"]:
        return "\n".join(lines + ["", "No eligible pair."]) + "\n"
    lines.extend(
        [
            "",
            "## Paired scores",
            "",
            "| Base vs | Items / groups | Base | Other | Δ pp [95% CI] | Improved / decreased | Rescued / regressed | Score flips | Text changes / observed |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    for name, v in s["comparisons"].items():
        lo, hi = v["ci95"]
        changes = "n/a" if v["text_changes"] is None else v["text_changes"]
        lines.append(
            f"| {name} | {v['n']} / {v['groups']} | {fmt(v['base_mean'])} | {fmt(v['other_mean'])} | "
            f"{v['delta'] * 100:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] | {v['improved']} / {v['decreased']} | "
            f"{v['rescues']} / {v['regressions']} | {v['score_flips']} | {changes} / {v['text_pairs']} |"
        )
    lines += [
        "",
        f"Percentile intervals use {s['n_boot']} paired group draws, seed {s['seed']}. "
        "A rescue crosses from partial or zero credit to full credit.",
    ]
    if s["comparisons"]["candidate"]["groups"] < 2:
        lines.append(
            "Only one independent group was observed. The bootstrap interval is degenerate."
        )
    if "unstable_overlap" in s:
        lines += [
            "",
            f"**Overlapping score flips ({len(s['unstable_overlap'])})**: "
            + (", ".join(map(code_span, s["unstable_overlap"])) or "none"),
            "One rerun gives a single observed comparison. Estimating run-to-run variability requires repeated runs.",
        ]
    for name, v in s["comparisons"].items():
        lines += [
            "",
            f"### Largest full-credit transitions · {name}",
            "",
            "| Direction | ID | Group | Base | Other | Δ pp |",
            "|---|---|---|---:|---:|---:|",
        ]
        for kind, label in (("top_rescues", "rescue"), ("top_regressions", "regression")):
            for r in v[kind]:
                lines.append(
                    f"| {label} | {safe(r['id'])} | {safe(r['group_id'])} | {fmt(r['base'])} | "
                    f"{fmt(r['other'])} | {100 * r['delta']:+.2f} |"
                )
    if s["refusal"]:
        lines += [
            "",
            "## Refusal audit",
            "",
            "| Run | Labeled / scored | True refusals / positives | False refusals / negatives | TPR | FPR | AUROC | AUPRC (AP) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, v in s["refusal"].items():
            m = v["all"]
            z = m["actual"]
            lines.append(
                f"| {name} | {m['labeled']} / {m['scored']} | {z['true_refusals']} / {z['positives']} | "
                f"{z['false_refusals']} / {z['negatives']} | {fmt(z['tpr'])} | {fmt(z['fpr'])} | {fmt(m['auroc'])} | {fmt(m['auprc_ap'])} |"
            )
        for name, v in s["refusal"].items():
            if "calibration" in v:
                c = v["calibration"]
                t, cal = c["test"], c["calibration"]
                lines += [
                    "",
                    f"**{name} calibration** · target FPR {fmt(c['target_fpr'])}, "
                    f"threshold {c['threshold']} (strict >), excluded sibling rows {c['excluded_siblings']}.",
                ]
                if t is None:
                    lines.append("Threshold unavailable: no scored calibration negatives.")
                else:
                    lines.append(
                        f"Calibration FPR {fmt(cal['fpr'])} ({cal['false_refusals']}/{cal['negatives']}). "
                        f"Group-disjoint test TPR {fmt(t['tpr'])} ({t['true_refusals']}/{t['positives']}), "
                        f"actual FPR {fmt(t['fpr'])} ({t['false_refusals']}/{t['negatives']})."
                    )
    if any(s["health"].values()):
        lines += [
            "",
            "## Generation health",
            "",
            "| Run | Cap hits / observed | Repeat stops / observed | Tokens mean / P95 / total (observed) |",
            "|---|---:|---:|---:|",
        ]
        for name, v in s["health"].items():
            counts = [
                f"{v[k]['count']} / {v[k]['observed']}" if k in v else "n/a"
                for k in ("truncated", "repeat_stopped")
            ]
            t = v.get("gen_tokens")
            tokens = (
                f"{t['mean']:.2f} / {t['p95']:.2f} / {t['total']} ({t['observed']})" if t else "n/a"
            )
            lines.append(f"| {name} | {counts[0]} | {counts[1]} | {tokens} |")
    if "leakage" in s:
        z = s["leakage"]
        lines += [
            "",
            "## Exact train/evaluation overlap",
            "",
            f"{z['unique_group_matches']} shared group identifiers, {z['unique_sha256_matches']} shared SHA-256 digests, "
            f"{len(z['item_ids'])} affected items. Scope: exact identifiers and hashes only; near duplicates require separate analysis.",
        ]
    return "\n".join(lines) + "\n"
