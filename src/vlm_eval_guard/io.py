"""Read typed JSONL and align runs before computing any metrics."""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


def identifier(value):
    if (
        type(value) not in (int, str)
        or not str(value).strip()
        or any(c in str(value) for c in "\r\n")
    ):
        raise ValueError("expected a nonempty string or integer identifier")
    return str(value)


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-fA-F0-9]{64}", value):
        raise ValueError("sha256 must contain 64 hexadecimal digits")
    return value.lower()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validated(row):
    row["id"] = identifier(row["id"])
    row["group_id"] = identifier(row.get("group_id", row["id"]))
    if not finite(row["score"]) or not 0 <= row["score"] <= 1:
        raise ValueError("score must be a finite number in [0, 1]")
    types = dict(
        raw_text=str,
        truncated=bool,
        repeat_stopped=bool,
        gen_tokens=int,
        is_unanswerable=bool,
        refused=bool,
        meta=dict,
    )
    for k, t in types.items():
        if k in row and type(row[k]) is not t:
            raise ValueError(f"{k} must have type {t.__name__}")
    if row.get("gen_tokens", 0) < 0:
        raise ValueError("gen_tokens must be nonnegative")
    if "refusal_score" in row and not finite(row["refusal_score"]):
        raise ValueError("refusal_score must be finite")
    if "sha256" in row:
        row["sha256"] = digest(row["sha256"])
    if "meta" in row:
        json.dumps(row["meta"], allow_nan=False)
    return row


def read_jsonl(path, validate):
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("expected a JSON object")
                yield validate(obj)
            except (ValueError, KeyError, OverflowError) as exc:
                raise ValueError(f"{path.name}:{n}: {exc}") from exc


@dataclass
class Run:
    rows: dict
    duplicates: dict
    n_rows: int


def read_run(path):
    rows, counts = {}, Counter()
    for row in read_jsonl(path, validated):
        i = row["id"]
        counts[i] += 1
        rows.setdefault(i, row)
    return Run(rows, {i: n for i, n in counts.items() if n > 1}, counts.total())


def align(runs, top_k=15):
    ids = set.union(*(set(run.rows) for run in runs.values()))
    missing = {name: sorted(ids - run.rows.keys()) for name, run in runs.items()}
    duplicates = {name: run.duplicates for name, run in runs.items()}
    common = set.intersection(*(set(run.rows) for run in runs.values()))
    clean, conflicts, label_conflicts, hash_conflicts = [], {}, {}, {}
    meta = defaultdict(list)
    for i in sorted(common):
        records = {k: run.rows[i] for k, run in runs.items()}
        groups = {k: r["group_id"] for k, r in records.items()}
        labels = {k: r["is_unanswerable"] for k, r in records.items() if "is_unanswerable" in r}
        hashes = {k: r["sha256"] for k, r in records.items() if "sha256" in r}
        if len(set(groups.values())) > 1:
            conflicts[i] = groups
        if len(set(labels.values())) > 1:
            label_conflicts[i] = labels
        if len(set(hashes.values())) > 1:
            hash_conflicts[i] = hashes
        if (
            i in conflicts
            or i in label_conflicts
            or i in hash_conflicts
            or any(i in d for d in duplicates.values())
        ):
            continue
        clean.append(i)
        configs = {k: r.get("meta", {}) for k, r in records.items()}
        for field in sorted(set.union(*(set(v) for v in configs.values()))):
            values = {k: v[field] for k, v in configs.items() if field in v}
            enc = json.dumps(values, sort_keys=True, ensure_ascii=False, allow_nan=False)
            if (
                len(values) != len(configs)
                or len({json.dumps(x, sort_keys=True) for x in values.values()}) > 1
            ):
                meta[field, enc].append(i)
    meta_differences = []
    for (field, encoded_values), matches in meta.items():
        all_aligned = len(matches) == len(clean)
        record = dict(
            field=field,
            values=json.loads(encoded_values),
            count=len(matches),
            all_aligned=all_aligned,
        )
        if all_aligned:
            record["sample_ids"] = matches[:top_k]
        else:
            record["ids"] = matches
        meta_differences.append(record)
    return clean, dict(
        rows={k: v.n_rows for k, v in runs.items()},
        union=len(ids),
        aligned=len(clean),
        missing=missing,
        duplicates=duplicates,
        group_conflicts=conflicts,
        label_conflicts=label_conflicts,
        sha256_conflicts=hash_conflicts,
        meta_differences=meta_differences,
    )
