from types import SimpleNamespace
import pytest
from rag.v2.compact import verbal_decode
from rag.v2.splits import read
from rag.v3.evidence import candidates, assess
from rag.v3.metrics import bootstrap
from rag.v3.policy import apply, conflict
from rag.v3.run import check, CONFIG
from rag.v3.report import case, decode
from rag.v3.split import SPLIT
from rag.v3.controls import controls

Q = "Aster increased speed in glass samples."
CTX = {"a:0": Q, "b:0": "Aster decreased speed in glass samples."}
CFG = read(CONFIG)
YES = {"SUPPORT": 0.98, "CONTRADICT": 0.01, "NEI": 0.01}
NO = {"SUPPORT": 0.01, "CONTRADICT": 0.98, "NEI": 0.01}
WEAK = {"SUPPORT": 0.01, "CONTRADICT": 0.01, "NEI": 0.98}


def test_locked_split():
    check()
    split = read(SPLIT)
    earlier = read("configs/v2-split.json")
    ids = set(split["final"])
    assert len(ids) == 120 and not ids.intersection(
        earlier["dev"]
        + earlier["final"]
        + read("reports/test_manifest.json")["ids"]
        + read("reports/dev_manifest.json")["ids"]
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_opposed_studies_abstain(reverse):
    ctx = dict(reversed(list(CTX.items()))) if reverse else CTX
    base = verbal_decode("Supported 2 High" if reverse else "Supported 1 High", ctx)
    scores = dict(single={"a:0": YES, "b:0": NO}, pairs={})
    result = apply(Q, ctx, base, scores, "verified", CFG)
    assert result["flagged"] == ["a:0", "b:0"] and result["insufficient"]
    assert result["status"] == "conflict" and not result["references"]


@pytest.mark.parametrize(
    "token,replacement", [("glass", "steel"), ("speed", "height"), ("Aster", "Other")]
)
def test_scope_mismatch(token, replacement):
    ctx = {**CTX, "b:0": CTX["b:0"].replace(token, replacement)}
    assert not conflict(Q, ctx, {"a:0": YES, "b:0": NO}, 0.9)


def test_weak_support_and_no_fabrication():
    ctx = {"a:0": "An unrelated measurement."}
    base = verbal_decode("Supported 1 High", ctx)
    assert (
        apply(Q, ctx, base, dict(single={"a:0": WEAK}, pairs={}), "verified", CFG)[
            "status"
        ]
        == "unverified"
    )
    with pytest.raises(ValueError):
        apply(
            Q, ctx, base, dict(single={"a:0": YES}, pairs={"b:0": YES}), "verified", CFG
        )
    assert apply(Q, ctx, base, {}, "baseline", CFG) == base


def test_complementary_citations():
    ctx = {"a:1": "The readings rose.", "a:0": "We measured speed."}
    base = verbal_decode("Supported 1 Medium", ctx)
    scores = dict(single={k: WEAK for k in ctx}, pairs={"a:0": YES})
    assert dict(candidates(ctx, "a:1")) == {
        "a:0": "We measured speed. The readings rose."
    }
    result = apply(Q, ctx, base, scores, "verified", CFG)
    assert result["references"] == list(ctx) and all(
        t in result["explanation"] for t in ctx.values()
    )
    d = SimpleNamespace(
        claims={"q": {"label": "SUPPORT", "evidence": {"a": [{"sentences": [0, 1]}]}}},
        sentences={"a": ["We measured speed.", "The readings rose."]},
    )
    assert case(d, "q", ctx, result)["grounded"]
    assert not case(d, "q", ctx, base)["grounded"]
    d.claims["q"]["evidence"]["a"][0]["sentences"] = [1]
    scored = case(d, "q", ctx, result)
    assert scored["grounded"] and not scored["all_refs_annotated"]


def test_no_cross_document_or_oversize_pairs():
    ctx = {**CTX, "a:2": "Word " * 120}
    assert not dict(candidates(ctx, "a:0"))


@pytest.mark.parametrize("raw", ["Unknown", "garbage", "Supported 9 High"])
def test_no_upgrading_abstentions_or_invalid(raw):
    base = verbal_decode(raw, CTX)
    assert apply(Q, CTX, base, assess(None, Q, CTX, base), "verified", CFG) == base


def test_trace_rejects_wrong_source():
    with pytest.raises(ValueError, match="Response drift"):
        decode(
            dict(
                context=list(CTX),
                calls=[dict(content='"Supported 1 High"')],
                verdict="SUPPORT",
                references=["b:0"],
            ),
            CTX,
        )


def test_rates_and_missing_denominators():
    a = dict(
        qid="1", gold="SUPPORT", pred="SUPPORT", grounded=True, all_refs_annotated=True
    )
    b = dict(
        qid="2", gold="NEI", pred="SUPPORT", grounded=False, all_refs_annotated=False
    )
    c = dict(b, pred="NEI")
    cfg = dict(reference="base", resamples=50, seed=4)
    groups = {
        "base": [a, b],
        "test": [a, c],
        "abstain": [dict(a, pred="NEI", grounded=False, all_refs_annotated=False), c],
    }
    out = {(r["arm"], r["metric"]): r for r in bootstrap(groups, cfg)}
    assert out["test", "groundedness"]["delta_low"] == 0.5
    assert out["test", "unsupported_rate"]["delta"] == -0.5
    assert out["test", "yield"]["delta"] == 0
    assert out["abstain", "groundedness"]["value"] is None
    with pytest.raises(ValueError):
        list(bootstrap({**groups, "bad": [c, a]}, cfg))


def test_counterbalanced_controls():
    controls_list = list(controls())
    assert len(controls_list) == len(set(x["qid"] for x in controls_list)) == 72
    for a, b in zip(controls_list[::2], controls_list[1::2]):
        assert a["gold"] == b["gold"] and a["context"] == b["context"]
        assert list(a["context"]) == list(reversed(b["context"]))
