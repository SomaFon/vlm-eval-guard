import re

import numpy as np

from .io import digest, identifier, read_jsonl


def health(rows):
    out = {}
    for key in ("truncated", "repeat_stopped"):
        values = [r[key] for r in rows if key in r]
        if values:
            out[key] = dict(observed=len(values), count=sum(values))
    tokens = [r["gen_tokens"] for r in rows if "gen_tokens" in r]
    if tokens:
        out["gen_tokens"] = dict(
            observed=len(tokens),
            total=sum(tokens),
            mean=float(np.mean(tokens)),
            p95=float(np.percentile(tokens, 95)),
        )
    return out


def identities(row):
    group = row.get("group_id", row.get("id"))
    group = identifier(group) if group is not None else None
    hashes = set()
    if "sha256" in row:
        hashes.add(digest(row["sha256"]))
    if group and re.fullmatch("[a-fA-F0-9]{64}", group):
        hashes.add(group.lower())
    if group is None and not hashes:
        raise ValueError("train manifest needs group_id, sha256 or id")
    return group, hashes


def leakage(path, runs, ids):
    train_groups, train_hashes = set(), set()
    for group, hashes in read_jsonl(path, identities):
        if group is not None:
            train_groups.add(group)
        train_hashes.update(hashes)
    shared_groups, shared_hashes, overlap_ids = set(), set(), []
    for i in ids:
        rows = [r.rows[i] for r in runs.values()]
        group = rows[0]["group_id"]
        hits = set.union(*(identities(r)[1] for r in rows)) & train_hashes
        if group in train_groups:
            shared_groups.add(group)
        if hits or group in train_groups:
            overlap_ids.append(i)
        shared_hashes.update(hits)
    return dict(
        unique_group_matches=len(shared_groups),
        unique_sha256_matches=len(shared_hashes),
        groups=sorted(shared_groups),
        hashes=sorted(shared_hashes),
        item_ids=overlap_ids,
    )
