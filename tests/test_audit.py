import json
from itertools import product
from pathlib import Path

import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from vlm_eval_guard.abstention import refusal
from vlm_eval_guard.cli import main
from vlm_eval_guard.io import align, read_run
from vlm_eval_guard.stats import paired


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return path


def row(i, score=0, **kwargs):
    return dict(id=i, score=score, **kwargs)


def test_bootstrap_resamples_whole_groups_with_item_weights(tmp_path):
    a = [
        row("a", 0, group_id="first"),
        row("b", 0, group_id="first"),
        row("c", 1, group_id="second"),
    ]
    b = [dict(r, score=1 - r["score"]) for r in a]
    runs = {
        "base": read_run(write(tmp_path / "a", a)),
        "candidate": read_run(write(tmp_path / "b", b)),
    }
    ids, _ = align(runs)
    result = paired(runs["base"].rows, runs["candidate"].rows, ids, 42, 5000, 3)
    assert result == paired(runs["base"].rows, runs["candidate"].rows, ids, 42, 5000, 3)
    sums, counts = [2, -1], [2, 1]
    possibilities = [
        sum(sums[i] for i in pair) / sum(counts[i] for i in pair)
        for pair in product(range(2), repeat=2)
    ]
    assert result["ci95"] == pytest.approx([min(possibilities), max(possibilities)])
    assert result["delta"] == pytest.approx(1 / 3)
    assert result["groups"] == 2


def test_alignment_excludes_ambiguous_rows_and_reports_meta(tmp_path):
    base = [
        row(1, meta={"model": "base"}),
        row("bad", group_id="one"),
        row("duplicate"),
        row("duplicate"),
        row("only-base"),
        row("label", is_unanswerable=True),
    ]
    other = [
        row("1", 1, meta={"model": "updated"}),
        row("bad", group_id="two"),
        row("duplicate"),
        row("only-other"),
        row("label", is_unanswerable=False),
    ]
    runs = {
        "base": read_run(write(tmp_path / "a", base)),
        "candidate": read_run(write(tmp_path / "b", other)),
    }
    ids, info = align(runs)
    assert ids == ["1"]
    assert info["duplicates"]["base"] == {"duplicate": 2}
    assert info["missing"] == {"base": ["only-other"], "candidate": ["only-base"]}
    assert info["group_conflicts"] == {"bad": {"base": "one", "candidate": "two"}}
    assert "label" in info["label_conflicts"]
    assert info["meta_differences"] == [
        {
            "field": "model",
            "values": {"base": "base", "candidate": "updated"},
            "count": 1,
            "all_aligned": True,
            "sample_ids": ["1"],
        }
    ]


@pytest.mark.parametrize("top_k", [0, 1])
def test_cli_bounds_full_metadata_diffs_and_keeps_partial_ids(tmp_path, top_k):
    base_meta = {"model": "<base>&", "batch_config": "common"}
    base = write(tmp_path / "base", [row(i, meta=base_meta) for i in ("c", "b", "a")])
    candidate = write(
        tmp_path / "candidate",
        [
            row(i, 1, meta={"model": "`updated`", "batch_config": batch})
            for i, batch in [("b", "changed"), ("c", "common"), ("a", "changed")]
        ],
    )
    out, js = tmp_path / "report.md", tmp_path / "summary.json"
    assert main(
        [
            "audit", str(base), str(candidate), "--top-k", str(top_k),
            "--n-boot", "10", "--out", str(out), "--json-out", str(js),
        ]
    ) == 0
    records = json.loads(js.read_text(encoding="utf8"))["alignment"]["meta_differences"]
    by_field = {r["field"]: r for r in records}
    assert by_field["model"] == {
        "field": "model",
        "values": {"base": "<base>&", "candidate": "`updated`"},
        "count": 3,
        "all_aligned": True,
        "sample_ids": ["a"][:top_k],
    }
    assert by_field["batch_config"] == {
        "field": "batch_config",
        "values": {"base": "common", "candidate": "changed"},
        "count": 2,
        "all_aligned": False,
        "ids": ["a", "b"],
    }
    report = out.read_text(encoding="utf8")
    assert "Input rows: `base=3, candidate=3`." in report
    assert '``{"base": "<base>&", "candidate": "`updated`"}`` on 3 aligned items.' in report
    assert "&quot;" not in report


@pytest.mark.parametrize(
    "fields",
    [
        {"score": True},
        {"score": 2},
        {"score": float("nan")},
        {"id": False},
        {"gen_tokens": -1},
        {"truncated": 1},
        {"is_unanswerable": "false"},
        {"refusal_score": float("inf")},
        {"meta": {"value": float("nan")}},
        {"group_id": None},
        {"sha256": "abc"},
        {"raw_text": None},
    ],
)
def test_invalid_jsonl_value_fails_with_line_number(tmp_path, fields):
    with pytest.raises(ValueError, match=r"bad.jsonl:2"):
        read_run(write(tmp_path / "bad.jsonl", [row(1), dict(row(2), **fields)]))


@pytest.mark.parametrize(
    ("a", "b", "improved", "decreased", "rescues", "regressions"),
    [
        ([0, 0.25, 1, 0.8], [0.3, 1, 0.9, 0.4], 2, 2, 1, 1),
        ([0, 0, 1, 1], [1, 0, 0, 1], 1, 1, 1, 1),
    ],
)
def test_partial_and_binary(tmp_path, a, b, improved, decreased, rescues, regressions):
    x = read_run(write(tmp_path / "a", [row(i, s) for i, s in enumerate(a)]))
    y = read_run(write(tmp_path / "b", [row(i, s) for i, s in enumerate(b)]))
    result = paired(x.rows, y.rows, sorted(x.rows), 17, 30, 1)
    assert (result["improved"], result["decreased"], result["rescues"], result["regressions"]) == (
        improved,
        decreased,
        rescues,
        regressions,
    )
    assert result["text_pairs"] == 0 and result["text_changes"] is None
    assert result["top_rescues"][0]["id"] == ("1" if a[1] == 0.25 else "0")


def test_refusal_matches_sklearn_and_uses_observed_flags():
    scores = [0.8, 0.2, 0.8, 0.7, 0.3, 0.35]
    labels = [False, False, True, True, False, True]
    decisions = [False, True, True, False, False, True]
    data = [
        row(str(i), group_id=str(i), is_unanswerable=y, refusal_score=s, refused=r)
        for i, (y, s, r) in enumerate(zip(labels, scores, decisions))
    ]
    result = refusal(data)["all"]
    assert result["auroc"] == pytest.approx(roc_auc_score(labels, scores), abs=1e-10, rel=0)
    assert result["auprc_ap"] == pytest.approx(
        average_precision_score(labels, scores), abs=1e-10, rel=0
    )
    assert result["actual"]["tpr"] == 2 / 3
    assert result["actual"]["fpr"] == 1 / 3
    assert refusal(data[:2])["all"]["auroc"] is None


def test_calibration_uses_only_cal_ids_and_excludes_their_groups():
    table = [
        ("cal-1", "g1", False, 0.5),
        ("cal-2", "g2", False, 0.5),
        ("sibling", "g1", False, 0.95),
        ("test-neg", "g3", False, 0.6),
        ("test-pos", "g4", True, 0.9),
    ]
    data = [row(i, group_id=g, is_unanswerable=y, refusal_score=s) for i, g, y, s in table]
    result = refusal(data, {"cal-1", "cal-2"}, 0.5)["calibration"]
    assert result["threshold"] == 0.5
    assert result["calibration"]["fpr"] == 0
    assert result["excluded_siblings"] == 1 and result["test"]["n"] == 2
    assert result["test"]["fpr"] == result["test"]["tpr"] == 1
    assert refusal(data, {"test-pos"})["calibration"]["threshold"] is None


def test_cli_repeat_overlap_and_exact_leakage(tmp_path):
    digest = "A" * 64
    a = [
        row("x", 1, group_id="doc", raw_text="a", gen_tokens=10, sha256=digest),
        row("y", 0.5, group_id="doc", truncated=True),
        row("z", 0, group_id="other"),
    ]
    b = [dict(a[0], score=0, raw_text="b"), dict(a[1], score=1), a[2]]
    c = [dict(a[0], score=0.5, raw_text="c"), a[1], dict(a[2], score=1)]
    inputs = [write(tmp_path / name, rows) for name, rows in zip(("a", "b", "c"), (a, b, c))]
    train = write(tmp_path / "train", [{"group_id": "doc"}, {"sha256": digest.lower()}])
    out, js = tmp_path / "report.md", tmp_path / "summary.json"
    assert (
        main(
            [
                "audit",
                *map(str, inputs[:2]),
                "--repeat",
                str(inputs[2]),
                "--train-manifest",
                str(train),
                "--out",
                str(out),
                "--json-out",
                str(js),
            ]
        )
        == 0
    )
    s = json.loads(js.read_text(encoding="utf8"))
    assert s["unstable_overlap"] == ["x"]
    assert s["comparisons"]["candidate"]["text_changes"] == 1
    assert s["comparisons"]["repeat"]["score_flips"] == 2
    assert s["health"]["base"]["gen_tokens"]["p95"] == 10
    assert s["health"]["base"]["truncated"] == {"observed": 1, "count": 1}
    assert s["leakage"]["unique_sha256_matches"] == s["leakage"]["unique_group_matches"] == 1
    assert s["leakage"]["item_ids"] == ["x", "y"]
    report = out.read_text(encoding="utf8")
    assert "1 shared group identifiers, 1 shared SHA-256 digests" in report
    assert "**Overlapping score flips (1)**: `x`" in report


def test_empty_intersection_reports_and_returns_nonzero(tmp_path):
    a = write(tmp_path / "a", [row("a")])
    b = write(tmp_path / "b", [row("b")])
    p = tmp_path / "out.md"
    assert main(["audit", str(a), str(b), "--out", str(p)]) == 2
    assert "No eligible pair" in p.read_text(encoding="utf8")


def test_output_path_cannot_be_an_input(tmp_path):
    a = write(tmp_path / "a", [row("a")])
    b = write(tmp_path / "b", [row("a")])
    with pytest.raises(SystemExit, match="2"):
        main(["audit", str(a), str(b), "--out", str(a)])
    assert len(read_run(a).rows) == 1


def test_historical_example_retains_replay_counts(capsys):
    p = Path(__file__).resolve().parents[1] / "examples" / "chart_partial_audit"
    assert (
        main(
            [
                "audit",
                str(p / "base.jsonl"),
                str(p / "cand.jsonl"),
                "--repeat",
                str(p / "base_rerun.jsonl"),
                "--cal-ids",
                str(p / "cal_ids.txt"),
            ]
        )
        == 0
    )
    report = capsys.readouterr().out
    assert "54 / 500" in report and "+1.11" in report
    assert "Group-disjoint test TPR" in report
