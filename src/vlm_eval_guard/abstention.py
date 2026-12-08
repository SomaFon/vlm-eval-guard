"""Rejection is positive. Higher scores indicate stronger refusal."""

from decimal import Decimal

from sklearn.metrics import average_precision_score, roc_auc_score


def rates(pairs):
    positives = sum(label for label, _ in pairs)
    negatives = len(pairs) - positives
    tp = sum(label and reject for label, reject in pairs)
    fp = sum(not label and reject for label, reject in pairs)
    return dict(
        n=len(pairs),
        positives=positives,
        negatives=negatives,
        true_refusals=tp,
        false_refusals=fp,
        tpr=tp / positives if positives else None,
        fpr=fp / negatives if negatives else None,
    )


def calibrate(rows, target):
    negatives = sorted((r["refusal_score"] for r in rows if not r["is_unanswerable"]), reverse=True)
    if not negatives:
        return None
    # Strict > avoids splitting tied scores. Exactly k negatives may be rejected.
    k = int(Decimal(str(target)) * len(negatives))
    return negatives[k]


def refusal(rows, cal_ids=None, target=0.05):
    labeled = [r for r in rows if "is_unanswerable" in r]
    if not labeled:
        return None

    def metrics(subset):
        observed = [(r["is_unanswerable"], r["refused"]) for r in subset if "refused" in r]
        scored = [r for r in subset if "refusal_score" in r]
        labels = [r["is_unanswerable"] for r in scored]
        scores = [r["refusal_score"] for r in scored]
        both = len(set(labels)) == 2
        return dict(
            labeled=len(subset),
            actual=rates(observed),
            scored=len(scored),
            auroc=float(roc_auc_score(labels, scores)) if both else None,
            auprc_ap=float(average_precision_score(labels, scores)) if both else None,
        )

    out = dict(all=metrics(labeled))
    if cal_ids is not None:
        groups = {r["group_id"] for r in rows if r["id"] in cal_ids}
        cal = [r for r in labeled if r["id"] in cal_ids and "refusal_score" in r]
        test = [r for r in labeled if r["group_id"] not in groups]
        threshold = calibrate(cal, target)

        def applied(rr):
            if threshold is None:
                return None
            return rates(
                [
                    (r["is_unanswerable"], r["refusal_score"] > threshold)
                    for r in rr
                    if "refusal_score" in r
                ]
            )

        out["calibration"] = dict(
            target_fpr=target,
            threshold=threshold,
            operator=">",
            n_cal_groups=len(groups),
            calibration=applied(cal),
            test=applied(test),
            test_metrics=metrics(test),
            excluded_siblings=sum(r["group_id"] in groups and r["id"] not in cal_ids for r in rows),
        )
    return out
