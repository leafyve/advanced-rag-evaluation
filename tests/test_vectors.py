import numpy as np
import pytest
from rag.chunks import Chunk
from rag.v2.vectors import Persistent, Flat

A = Chunk("a", 0, 1, "alpha", {"lang": "en"})
A2 = Chunk("a", 1, 2, "second", {"lang": "en"})
B = Chunk("b", 0, 1, "beta", {"lang": "de"})
V = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype="float32")


def test_persistence(tmp_path):
    with Persistent(tmp_path, 2, "test") as store:
        store.ingest([A, A2, B], V, batch=1)
        store.ingest([A, A2, B], V, batch=2)
        assert store.count() == 3
        assert store.find(V[0], 2) == [A, B]
        assert store.find(V[0], 1, {"lang": "de"}) == [B]
    with Persistent(tmp_path, 2, "test") as store:
        assert store.find(V[2], 1) == [B]
        changed = Chunk("a", 0, 1, "changed", {"lang": "de"})
        store.replace("a", [changed], V[:1])
        assert store.count() == 2 and store.find(V[0], 1) == [changed]
        assert not store.find(V[0], 2, {"lang": "en"})
        with pytest.raises(ValueError):
            store.replace("a", [B], V[:1])
        with pytest.raises(ValueError):
            store.replace("a", [A], V[:1] * 0)
        assert store.find(V[0], 1) == [changed]
        store.delete("a")
        store.delete("a")
        assert store.find(V[0], 1) == [B]
    with pytest.raises(ValueError):
        with Persistent(tmp_path, 3, "test"):
            pass
    with Persistent(tmp_path, 2, "test") as store:
        assert store.count() == 1


def test_flat_filter():
    f = Flat([A, A2, B], V)
    assert f.find(V[0], 2) == [A, B]
    assert f.find(V[0], 1, {"lang": "de"}) == [B]


def test_filter_finds_result_below_initial_pool(tmp_path):
    distractors = [Chunk(str(i), 0, 1, "alpha", {"lang": "en"}) for i in range(6)]
    chunks = [*distractors, B]
    vectors = np.vstack([V[0]] * 6 + [V[2]])
    with Persistent(tmp_path, 2) as persistent:
        persistent.ingest(chunks, vectors)
        for backend in (persistent, Flat(chunks, vectors)):
            assert backend.find(V[0], 1, {"lang": "de"}) == [B]
