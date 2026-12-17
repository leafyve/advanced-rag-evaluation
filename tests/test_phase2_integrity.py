from types import SimpleNamespace
from rag.v2.judge import rubric
from rag.v2.compact import decode, verbal_decode
from rag.v2.context import Windows
from rag.v2.scoring import score
from rag.v2.splits import read
from rag.data import Document


def fixture():
    ref = {
        "label": "CONTRADICT",
        "evidence": {"1": [{"sentences": [0]}]},
        "cited_doc_ids": [1],
    }
    docs = [
        Document("1", "Trial", "X fell. Nothing else.", {}),
        Document("2", "Other", "Dogs sleep.", {}),
    ]
    return SimpleNamespace(
        claims={"q": ref},
        sentences={"1": ["X fell.", "Nothing else."], "2": ["Dogs sleep."]},
        queries={"q": "X rose"},
        docs=docs,
    )


def test_gold_isolated():
    d = fixture()
    w = Windows(d)
    ctx = w.diagnostic("q", "oracle")
    assert "X fell." in ctx.values() and "CONTRADICT" not in str(ctx)
    d.claims["q"]["label"] = "SUPPORT"
    assert ctx == w.diagnostic("q", "oracle")
    assert "X fell." not in w.diagnostic("q", "incomplete").values()
    assert list(w.diagnostic("q", "irrelevant").values()) == ["Dogs sleep."]


def test_unsupported_answer():
    d = fixture()
    ctx = {"2:0": "Dogs sleep."}
    r = score(
        dict(
            qid="q",
            system="verbal",
            context=ctx,
            calls=[],
            **verbal_decode('"Refuted 1 High"', ctx),
        ),
        d,
        "window",
    )
    assert r["pred"] == r["gold"] and not r["grounded"] and not r["citation_correct"]


def test_verdict_first():
    ctx = {"1:0": "X fell."}
    assert decode('"C1M"', ctx)["verdict"] == "CONTRADICT"
    assert verbal_decode("Refuted 1 High", ctx)["references"] == ["1:0"]
    assert verbal_decode("Unknown", ctx)["insufficient"]
    assert not verbal_decode("Supported 2 Low", ctx)["valid"]
    assert not decode('"S0H"', ctx)["valid"]


def test_judge_failure():
    assert rubric({"entity": False, "direction": True, "sufficient": True}) is None
    assert rubric({"entity": 1, "direction": True, "sufficient": True}) is None
    assert rubric({"entity": True, "direction": False, "sufficient": False}) is False
    assert rubric({}) is None


def test_reserved_split():
    split = read("configs/v2-split.json")
    used = set(
        read("reports/test_manifest.json")["ids"]
        + read("reports/dev_manifest.json")["ids"]
    )
    assert len(set(split["final"])) == 120 and not used.intersection(split["final"])
    assert set(split["dev"]) <= used
