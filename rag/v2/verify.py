"""Single-claim inference over the frozen Phase 2 protocol."""

import argparse
import json
from dataclasses import asdict
from rag.data import load
from rag.download import CONFIG
from rag.chunks import split
from rag.models import Encoder, cached
from .vectors import Persistent, Flat, Hybrid
from .store import ensure
from .context import Windows
from .compact import compact
from .runtime import Local
from .final import locked
from .splits import ROOT


def verify(q, model, backend):
    spec = locked()
    if spec["method"] != "verbal":
        raise ValueError("This example requires the verbal protocol")
    data = load()
    chunks = split(data.docs, "sentence", **CONFIG["chunk"])
    encoder = Encoder("l6")
    vectors, _ = cached(encoder, [c.text for c in chunks])
    if backend == "qdrant":
        name = ensure(ROOT / "qdrant", chunks, vectors)
        with Persistent(ROOT / "qdrant", vectors.shape[1], name) as store:
            hits = Hybrid(chunks, store, encoder).retrieve(q, 3)
    elif backend == "faiss":
        hits = Hybrid(chunks, Flat(chunks, vectors), encoder).retrieve(q, 3)
    else:
        raise ValueError(backend)
    ctx = Windows(data).select(q, [asdict(c) for c in hits], "window")
    result = compact(Local(model), q, ctx, verbal=True)
    return {**result, "retrieved": [c.id for c in hits]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("claim")
    p.add_argument("--model", choices=["3b", "4b", "7b"], default="4b")
    p.add_argument("--backend", choices=["faiss", "qdrant"], default="faiss")
    a = p.parse_args()
    print(json.dumps(verify(a.claim, a.model, a.backend), indent=2))
