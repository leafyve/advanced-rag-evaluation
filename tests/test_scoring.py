import pytest
from rag.v2.scoring import metrics, risk, error, comparison


def cases():
    return [
        dict(
            qid=str(i),
            gold=g,
            pred=y,
            confidence=p,
            grounded=False,
            citation_valid=None,
            citation_correct=None,
            complete_context=False,
        )
        for i, (g, y, p) in enumerate(
            [
                ("SUPPORT", "SUPPORT", 0.8),
                ("SUPPORT", "NEI", 0.4),
                ("NEI", "NEI", 0.7),
                ("CONTRADICT", "INVALID", None),
                ("CONTRADICT", "SUPPORT", 0.6),
            ]
        )
    ]


def test_scoring():
    t = metrics(cases())
    assert t["accuracy"] == t["coverage"] == 0.4 and t["selective_accuracy"] == 0.5
    assert t["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 3)
    assert t["confusion"]["CONTRADICT"]["INVALID"] == 1
    assert t["false_abstention"] == 0.25
    assert t["correct_abstention"] == 1


def test_risk():
    assert [r["risk"] for r in risk(cases())] == [0, 0.5]
    rows = [dict(r, pred="NEI") for r in cases()]
    assert metrics(rows)["selective_accuracy"] is None
    assert risk(rows) == []
    assert comparison(cases(), cases())["low"] == 0
    with pytest.raises(ValueError):
        comparison(rows, cases()[:-1])


def test_category():
    r = dict(
        pred="NEI",
        gold="SUPPORT",
        mode="window",
        has_paper=True,
        complete_context=False,
    )
    assert error(r) == "selection"
    assert error({**r, "complete_context": True}) == "false_abstention"
