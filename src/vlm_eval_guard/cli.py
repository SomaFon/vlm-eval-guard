import argparse
import json
import sys
from pathlib import Path

from .abstention import refusal
from .health import health, leakage
from .io import align, read_run
from .report import markdown
from .stats import paired


def audit(args):
    files = {"base": args.base, "candidate": args.cand}
    if args.repeat:
        files["repeat"] = args.repeat
    runs = {k: read_run(p) for k, p in files.items()}
    ids, alignment = align(runs, top_k=args.top_k)
    result = dict(schema_version=1, alignment=alignment, n_boot=args.n_boot, seed=args.seed)
    if not ids:
        return result
    cal = None
    if args.cal_ids:
        cal = set(args.cal_ids.read_text(encoding="utf-8-sig").splitlines()) - {""}
        if not cal or cal - set(ids):
            raise ValueError(
                f"calibration list empty or outside eligible intersection: {sorted(cal - set(ids))}"
            )
    base = runs["base"].rows
    result["comparisons"] = {
        k: paired(base, run.rows, ids, args.seed, args.n_boot, args.top_k)
        for k, run in runs.items()
        if k != "base"
    }
    if args.repeat:
        result["unstable_overlap"] = [
            i
            for i in ids
            if all(
                base[i]["score"] != run.rows[i]["score"] for k, run in runs.items() if k != "base"
            )
        ]
    result["health"], result["refusal"] = {}, {}
    for name, run in runs.items():
        rows = [run.rows[i] for i in ids]
        result["health"][name] = health(rows)
        metrics = refusal(rows, cal, args.target_fpr)
        if metrics:
            result["refusal"][name] = metrics
    if args.train_manifest:
        result["leakage"] = leakage(args.train_manifest, runs, ids)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vlm-eval-guard")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit", help="compare scored JSONL prediction logs")
    p.add_argument("base", type=Path)
    p.add_argument("cand", type=Path)
    for opt in ("repeat", "train-manifest", "cal-ids", "out", "json-out"):
        p.add_argument("--" + opt, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument(
        "--target-fpr", type=float, default=0.05, help="calibration FPR ceiling (default 0.05)"
    )
    args = parser.parse_args(argv)
    if args.seed < 0 or args.n_boot < 1 or args.top_k < 0 or not 0 <= args.target_fpr < 1:
        p.error("require seed >= 0, n-boot >= 1, top-k >= 0 and 0 <= target-fpr < 1")
    inputs = {
        x.resolve()
        for x in (args.base, args.cand, args.repeat, args.train_manifest, args.cal_ids)
        if x
    }
    outputs = [x.resolve() for x in (args.out, args.json_out) if x]
    if set(outputs) & inputs or len(set(outputs)) != len(outputs):
        p.error("output paths must be distinct from each other and from input paths")
    try:
        summary = audit(args)
        report = markdown(summary)
        if args.out:
            args.out.write_text(report, encoding="utf8")
        else:
            print(report, end="")
        if args.json_out:
            args.json_out.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf8",
            )
        return 0 if summary["alignment"]["aligned"] else 2
    except (OSError, ValueError) as exc:
        print(f"audit: {exc}", file=sys.stderr)
        return 2
