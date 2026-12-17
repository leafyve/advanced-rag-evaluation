"""Freeze once, retrieve once, generate once per claim, then verify locally."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from rag.data import load
from rag.v2.final import locked
from rag.v2.splits import read, write
from rag.v2.runtime import Local, logs
from rag.v2.compact import compact
from rag.v2.context import Windows
from .split import SPLIT, allocate
from .controls import controls
from .nli import REV, Examiner
from .evidence import assess

CACHE = Path(".cache/v3")
LOCK = Path("configs/v3-lock.json")
CONFIG = Path("configs/v3.json")


def fingerprint():
    locked()
    paths = [
        SPLIT,
        CONFIG,
        Path("configs/v2-final.json"),
        Path("configs/v2-split.json"),
    ]
    paths += [
        Path(f"rag/v3/{name}.py")
        for name in ("policy", "split", "controls", "evidence", "nli", "run")
    ]
    paths += [Path("rag/v2/runtime.py"), Path("rag/search.py"), Path("rag/data.py")]
    return {
        str(p.as_posix()): hashlib.sha256(
            p.read_text(encoding="utf8").encode()
        ).hexdigest()
        for p in paths
    }


def check():
    if read(LOCK) != fingerprint() or REV != read(CONFIG)["nli_revision"]:
        raise ValueError("Phase 3 protocol drift")


def freeze():
    if LOCK.exists() or any(
        (CACHE / name).exists() for name in ["rankings.json", "outputs.jsonl"]
    ):
        raise FileExistsError("Protocol already frozen or inference started")
    if allocate(load()) != read(SPLIT):
        raise ValueError("Split mismatch")
    write(LOCK, fingerprint())


def retrieve():
    from rag.benchmark import setup
    from rag.chunks import split
    from rag.models import Encoder
    from rag.search import Search

    setup()
    data = load()
    if allocate(data) != read(SPLIT):
        raise ValueError("Split mismatch")
    engine = Search(split(data.docs, "sentence", 96, 16), Encoder("l6"))
    path = CACHE / "rankings.json"
    if path.exists():
        raise FileExistsError(path)
    rankings = {}
    for i in read(SPLIT)["final"]:
        t = perf_counter()
        hits = engine.retrieve(data.queries[i], "hybrid", 3)
        rankings[i] = dict(docs=[h.doc for h in hits], ms=1000 * (perf_counter() - t))
    write(path, rankings)


def inputs(data, rankings):
    windows = Windows(data)
    if list(rankings) != read(SPLIT)["final"]:
        raise ValueError("Ranking ID mismatch")
    for i, row in rankings.items():
        q = data.queries[i]
        yield i, q, windows.select(q, [{"doc": d} for d in row["docs"]], "window")
    for r in controls():
        yield r["qid"], r["claim"], r["context"]


def generate():
    path = CACHE / "outputs.jsonl"
    prior = logs(path) if path.exists() else []
    plan = list(inputs(load(), read(CACHE / "rankings.json")))
    if [r["qid"] for r in prior] != [x[0] for x in plan[: len(prior)]]:
        raise ValueError("Run mismatch")
    if len(prior) == len(plan):
        raise FileExistsError(path)
    client = Local(read(CONFIG)["model"])
    try:
        client.warmup()
        with path.open("a", encoding="utf8") as f:
            for j, (i, q, ctx) in enumerate(plan[len(prior) :], len(prior) + 1):
                client.calls.clear()
                result = compact(client, q, ctx, True)
                row = dict(
                    qid=i,
                    context=list(ctx),
                    calls=client.calls,
                    verdict=result["verdict"],
                    references=result["references"],
                )
                print(json.dumps(row), file=f, flush=True)
                if j % 10 == 0 or j == len(plan):
                    print(j, "/", len(plan), flush=True)
    finally:
        client.release()


def examine():
    rows = logs(CACHE / "outputs.jsonl")
    plan = inputs(load(), read(CACHE / "rankings.json"))
    examiner = Examiner()
    results = []
    for r, (i, q, ctx) in zip(rows, plan, strict=True):
        if r["qid"] != i or r["context"] != list(ctx):
            raise ValueError("Context drift")
        t = perf_counter()
        scores = assess(examiner, q, ctx, r)
        results.append(
            dict(**r, scores=scores, verification_ms=1000 * (perf_counter() - t))
        )
    path = CACHE / "traces.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, results)
    print(len(results), "records", examiner.device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "retrieve", "generate", "examine"])
    stage = p.parse_args().stage
    CACHE.mkdir(exist_ok=True, parents=True)
    if stage != "freeze":
        check()
    {"freeze": freeze, "retrieve": retrieve, "generate": generate, "examine": examine}[
        stage
    ]()
