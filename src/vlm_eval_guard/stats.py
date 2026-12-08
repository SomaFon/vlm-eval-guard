"""Item-weighted paired means with whole-group resampling."""

import numpy as np


def paired(base, other, ids, seed, n_boot, top_k):
    a = np.array([base[i]["score"] for i in ids], dtype=float)
    b = np.array([other[i]["score"] for i in ids], dtype=float)
    delta = b - a
    # Use one representative per declared group, regardless of input row order.
    _, groups = np.unique([base[i]["group_id"] for i in ids], return_inverse=True)
    counts = np.bincount(groups)
    ng = len(counts)
    sums = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    chunk = max(1, min(n_boot, 250_000 // ng))
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        ix = rng.integers(ng, size=(k, ng))
        draws[start : start + k] = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)

    def top(mask):
        order = sorted(np.flatnonzero(mask), key=lambda j: (-abs(delta[j]), ids[j]))
        return [
            dict(
                id=ids[j], group_id=base[ids[j]]["group_id"], base=a[j], other=b[j], delta=delta[j]
            )
            for j in order[:top_k]
        ]

    rescued, lost = (a < 1) & (b == 1), (a == 1) & (b < 1)
    text_ids = [i for i in ids if "raw_text" in base[i] and "raw_text" in other[i]]
    return dict(
        n=len(ids),
        groups=ng,
        base_mean=float(a.mean()),
        other_mean=float(b.mean()),
        delta=float(delta.mean()),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        improved=int((delta > 0).sum()),
        decreased=int((delta < 0).sum()),
        score_flips=int((delta != 0).sum()),
        rescues=int(rescued.sum()),
        regressions=int(lost.sum()),
        top_rescues=top(rescued),
        top_regressions=top(lost),
        text_pairs=len(text_ids),
        text_changes=sum(base[i]["raw_text"] != other[i]["raw_text"] for i in text_ids)
        if text_ids
        else None,
    )
