from rag.v2.prompts import infer
from rag.v2.context import clauses
from rag.v2.stress import synthetic
from rag.v2.final import locked
from rag.v2.splits import read
from rag.v2.vectors import Hybrid, Flat
from rag.chunks import Chunk
import numpy as np


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, system, payload, schema, limit):
        self.requests.append(payload)
        return next(self.responses), 25, 14


def test_extract_reindexes_citation():
    client = Script({"e": [2]}, {"v": "C", "e": [1], "p": 95})
    out = infer(client, "X rises", {"7:0": "Trial", "8:2": "X fell."}, "extract")
    assert client.requests[-1]["evidence"] == {"1": "X fell."}
    assert out["references"] == ["8:2"] and out["verdict"] == "CONTRADICT"


def test_extraction_failure_is_not_nei():
    out = infer(Script({"e": [99]}), "X rises", {"7:0": "Trial"}, "extract")
    assert not out["valid"] and out["verdict"] == "INVALID"


def test_verify_can_correct():
    client = Script({"v": "S", "e": [1], "p": 95}, {"v": "C", "e": [1], "p": 95})
    out = infer(client, "X rises", {"8:2": "X fell."}, "verify")
    assert (
        client.requests[-1]["proposed"] == "SUPPORT" and out["verdict"] == "CONTRADICT"
    )


def test_compositional_aggregation():
    client = Script({"parts": ["S", "C"]}, {"v": "C", "e": [2], "p": 70})
    q = "X rises and Y falls"
    assert clauses(q) == ["X rises", "Y falls"]
    out = infer(client, q, {"1:2": "X rises", "2:0": "Y rises"}, "decompose")
    assert client.requests[-1]["components"] == {"X rises": "S", "Y falls": "C"}
    assert out["references"] == ["2:0"]


def test_synthetic_ids_separate():
    controls = list(synthetic())
    assert len(controls) == 18
    assert not set(c["qid"] for c in controls) & set(
        read("configs/v2-split.json")["final"]
    )


def test_locked_config():
    assert locked()["primary"] == "4b"


def test_backend_hybrid():
    chunks = [Chunk("a", 0, 1, "blue", {}), Chunk("b", 0, 1, "red", {})]

    class Stub:
        def encode(self, texts):
            return np.array([[1.0, 0.0]], dtype="float32")

    engine = Hybrid(chunks, Flat(chunks, np.eye(2, dtype="float32")), Stub())
    assert engine.retrieve("blue", 1) == chunks[:1]
    assert engine.retrieve(" ", 1) == []
