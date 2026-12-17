import math
import numpy as np
import pytest
from rag.data import Document, unique, dev_ids
from rag.chunks import split, Chunk
from rag.metrics import retrieval
from rag.search import Search, fusion, variants
from rag.models import cached


class Encoder:
    key = "fixture"

    def encode(self, texts):
        return np.array(
            [[1.0, 0.0] if "alpha" in s else [0.0, 1.0] for s in texts], dtype="float32"
        )


def test_data_duplicates():
    with pytest.raises(ValueError):
        unique([{"id": 1}, {"id": 1}], "id")


def test_data_leak():
    assert dev_ids({"a": " Foo!", "b": "Bar", "c": "foo"}, ["a", "b"], ["c"]) == ["b"]


@pytest.mark.parametrize("method", ["fixed", "sentence", "recursive", "semantic"])
def test_chunk_coverage(method):
    doc = Document(
        "D", "T", "alpha one two. Three four. Five six seven eight nine ten eleven.", {}
    )
    chunks = split([doc], method, 5, 1, Encoder().encode)
    assert len(set(c.id for c in chunks)) == len(chunks)
    assert all(c.end - c.start <= 5 and c.doc == "D" for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == len(doc.text.split())
    assert all(a.end - b.start == 1 for a, b in zip(chunks, chunks[1:]))


def test_chunk_invalid():
    with pytest.raises(ValueError):
        split([], "fixed", 4, 4)


def test_cache(tmp_path):
    e = Encoder()
    a, hit = cached(e, ["alpha"], tmp_path)
    assert not hit
    assert cached(e, ["alpha"], tmp_path)[1]
    assert not cached(e, ["beta"], tmp_path)[1]
    e.key = "new"
    assert not cached(e, ["alpha"], tmp_path)[1]
    assert np.linalg.norm(a) == pytest.approx(1)


def test_fusion():
    assert fusion([["b", "a"], ["c", "a"]], 60)[0] == "a"
    assert fusion([["b", "b"], ["a", "b"]], 60) == ["b", "a"]


def test_search(tmp_path):
    chunks = [
        Chunk(d, 0, 1, t, {"type": d}) for d, t in [("x", "alpha"), ("y", "beta")]
    ]
    engine = Search(
        chunks,
        Encoder(),
        lambda q, texts: [int(t == "beta") for t in texts],
        cache=tmp_path,
    )
    for method in ("dense", "hybrid", "bm25"):
        assert engine.retrieve("alpha", method, 1)[0].doc == "x"
    assert engine.retrieve("alpha", "rerank", 1)[0].doc == "y"
    assert engine.retrieve("alpha", "dense", 1, {"type": "y"})[0].doc == "y"
    assert engine.retrieve("xyz", "bm25", 1) == []
    assert engine.retrieve("", "dense", 1) == []
    assert engine.retrieve("alpha", "hybrid", 1, {"type": "z"}) == []


def test_query():
    q = "A high dose increases BP and reduces heart rate"
    assert len(variants(q, "decompose")) == 2
    assert q in variants(q, "multi")
    assert "not" in variants("This is not true", "rewrite")[0]


def test_metric():
    m = retrieval(["x", "b", "b", "a"], {"a": 2, "b": 1}, 2)
    assert m["recall"] == m["precision"] == m["rr"] == 0.5
    assert m["ndcg"] == pytest.approx((1 / math.log2(3)) / (3 + 1 / math.log2(3)))
    assert not any(retrieval([], {}, 3).values())
