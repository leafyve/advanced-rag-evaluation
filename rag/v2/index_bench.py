"""One cold build per backend, independent process RSS and identical query vectors."""

import argparse
import gc
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
import faiss
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from rag.chunks import split
from rag.data import load
from rag.metrics import retrieval
from rag.models import Encoder, cached
from .vectors import Flat, Persistent
from .splits import ROOT, write, read


def inputs():
    data = load()
    chunks = split(data.docs, "sentence", 96, 16)
    ids = read("reports/dev_manifest.json")["ids"]
    return data, chunks, ids


def materialize():
    data, chunks, ids = inputs()
    encoder = Encoder("l6")
    vectors, _ = cached(encoder, [c.text for c in chunks])
    np.save(ROOT / "doc.npy", vectors)
    np.save(ROOT / "query.npy", encoder.encode([data.queries[i] for i in ids]))


def rss():
    return psutil.Process().memory_info().rss / 2**20


def measure(kind, folder):
    data, chunks, ids = inputs()
    vectors = np.load(ROOT / "doc.npy")
    queries = np.load(ROOT / "query.npy")
    if kind == "qdrant":
        import qdrant_client

        assert qdrant_client.QdrantClient
    faiss.omp_set_num_threads(1)
    gc.collect()
    before = rss()
    t = perf_counter()
    if kind == "faiss":
        store = Flat(chunks, vectors)
        faiss.write_index(store.index, str(folder / "index.faiss"))
    else:
        store = Persistent(folder, 384)
        store.ingest(chunks, vectors)
    build = perf_counter() - t
    post = rss()
    t = perf_counter()
    if kind == "faiss":
        store.index = faiss.read_index(str(folder / "index.faiss"))
    else:
        store.client.close()
        del store
        gc.collect()
        store = Persistent(folder, 384)
        if store.count() != len(chunks):
            raise RuntimeError("Incomplete recovery")
    reopen = perf_counter() - t
    rows = []
    with threadpool_limits(limits=1):
        store.find(queries[0], 10)
        for i, q in zip(ids, queries, strict=True):
            t = perf_counter()
            hits = store.find(q, 10)
            ms = (perf_counter() - t) * 1000
            docs = [c.doc for c in hits]
            rows.append(
                dict(
                    qid=i,
                    ms=ms,
                    ranking=docs,
                    **retrieval(docs, data.qrels["dev"][i], 10),
                )
            )
    after = rss()
    if kind == "qdrant":
        store.client.close()
    summary = dict(
        backend=kind,
        chunks=len(chunks),
        build_s=build,
        reopen_s=reopen,
        rss_before_mib=before,
        rss_build_delta_mib=post - before,
        rss_query_delta_mib=after - before,
        disk_mib=sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        / 2**20,
        **{
            k: float(np.mean([r[k] for r in rows]))
            for k in ["ms", "recall", "precision", "rr", "ndcg"]
        },
        p95_ms=float(np.percentile([r["ms"] for r in rows], 95)),
    )
    print(summary, flush=True)
    write(ROOT / (kind + ".json"), dict(summary=summary, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["faiss", "qdrant"])
    args = parser.parse_args()
    if args.backend:
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            measure(args.backend, Path(folder))
    else:
        materialize()
        for name in ["faiss", "qdrant"]:
            subprocess.run(
                [sys.executable, "-m", "rag.v2.index_bench", "--backend", name],
                check=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )
