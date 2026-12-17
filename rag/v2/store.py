"""Persist a reusable SciFact collection, independently from the timed build."""

import argparse
from hashlib import sha256
import numpy as np
from .vectors import Persistent, Hybrid, Flat
from .splits import ROOT, write, read
from rag.data import load
from rag.chunks import split
from rag.download import CONFIG
from rag.models import Encoder, cached


def ensure(path, chunks, vectors):
    fingerprint = sha256()
    for c in chunks:
        fingerprint.update((c.id + "\n" + c.text + "\n").encode())
    fingerprint.update(vectors.data)
    manifest = path / "ingested.json"
    expected = dict(
        sha256=fingerprint.hexdigest(),
        revision=CONFIG["models"]["l6"][1],
        count=len(chunks),
    )
    name = "scifact_" + expected["sha256"][:16]
    with Persistent(path, vectors.shape[1], name) as store:
        if (
            not manifest.exists()
            or read(manifest) != expected
            or store.count() != len(chunks)
        ):
            store.ingest(chunks, vectors)
            if store.count() != len(chunks):
                raise ValueError("Unexpected point count")
            write(manifest, expected)
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query")
    p.add_argument("--backend", choices=["faiss", "qdrant"], default="qdrant")
    p.add_argument("-k", type=int, default=3)
    args = p.parse_args()
    chunks = split(load().docs, "sentence", **CONFIG["chunk"])
    if args.query or not (ROOT / "doc.npy").exists():
        encoder = Encoder("l6")
        vectors, _ = cached(encoder, [c.text for c in chunks])
    else:
        vectors = np.load(ROOT / "doc.npy")
    if args.backend == "qdrant":
        name = ensure(ROOT / "qdrant", chunks, vectors)
        with Persistent(ROOT / "qdrant", vectors.shape[1], name) as store:
            print(name, store.count())
            if args.query:
                hits = Hybrid(chunks, store, encoder).retrieve(args.query, args.k)
    elif args.query:
        hits = Hybrid(chunks, Flat(chunks, vectors), encoder).retrieve(
            args.query, args.k
        )
    if args.query:
        for c in hits:
            print(c.id, c.text.splitlines()[0])


if __name__ == "__main__":
    main()
