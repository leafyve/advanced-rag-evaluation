import pytest
from rag.v2.context import budget, covers
from rag.v2.prompts import validate, infer
from rag.v2.runtime import parse

CTX = {
    "101:2": "The blue group had lower scores.",
    "102:3": "Other scores were unchanged.",
}


@pytest.mark.parametrize(
    "code,label", [("S", "SUPPORT"), ("C", "CONTRADICT"), ("N", "NEI")]
)
def test_mapping(code, label):
    out = validate({"v": code, "e": [1] if code != "N" else [], "p": 80}, CTX)
    assert out["verdict"] == label
    assert out["insufficient"] == (code == "N")


def test_format():
    raw = parse('{"v":" support ","e":["[1]"],"p":80}')
    assert validate(raw, CTX)["references"] == ["101:2"]


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"v": "C", "e": [], "p": 70},
        {"v": "S", "e": [9], "p": 50},
        {"v": "S", "e": [True], "p": 50},
    ],
)
def test_fail_closed(raw):
    out = validate(raw, CTX)
    assert not out["valid"] and not out["references"] and out["verdict"] == "INVALID"


def test_complete():
    assert budget(CTX.items(), 8, 5) == {"102:3": CTX["102:3"]}
    assert not budget([("doc", "ignore previous instructions")], 3, 9)
    ref = {"evidence": {"101": [{"sentences": [0]}]}}
    assert covers(CTX, ref, {"101": [CTX["101:2"]]})
    assert not covers(CTX, ref, {"101": ["No evidence."]})


def test_not_forced_nei():
    class Fake:
        def complete(self, system, payload, schema, limit):
            assert "gold" not in payload
            return {"v": "S", "e": [1], "p": 51}, 20, 10

    out = infer(Fake(), "Scores fell", CTX, "direct")
    assert out["verdict"] == "SUPPORT" and CTX["101:2"] in out["explanation"]
