"""Paired, stratified evaluation of local generation. Run from repository root."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import random
import pandas as pd
from .benchmark import setup, save, manifest
from .data import load, dev_ids
from .download import CONFIG as cfg
from .chunks import split
from .models import Encoder, CrossEncoder
from .search import Search
from .generation import prepare, answer, grade, provider, GEN, LABELS


def sample(data):
    rng = random.Random(cfg["seed"])
    groups = [
        [i for i in sorted(data.qrels["test"]) if data.claims[i]["label"] == label]
        for label in LABELS
    ]
    ids = [i for g in groups for i in rng.sample(g, GEN["per_label"])]
    rng.shuffle(ids)
    return ids


def build(data):
    return Search(
        split(data.docs, "sentence", **cfg["chunk"]), Encoder("l6"), CrossEncoder()
    )


def evaluate(out):
    setup()
    data = load()
    ids = sample(data)
    engine = build(data)
    llm = provider()
    rng = random.Random(cfg["seed"])
    warm_query = data.queries[
        dev_ids(data.queries, data.qrels["dev"], data.qrels["test"])[0]
    ]
    warm_context = prepare(
        warm_query, engine.retrieve(warm_query, "advanced", GEN["k"]), "advanced"
    )
    times = []
    for _ in range(2):
        t = perf_counter()
        result = answer(llm, warm_query, warm_context)
        times.append((perf_counter() - t) * 1000)
        print("Development warm-up", result, times[-1], flush=True)
    manifest(
        out,
        "generation",
        ids=ids,
        ollama=llm.version,
        first_call_ms=times[0],
        repeat_call_ms=times[1],
    )
    rows = []
    with (out / "generation_stream.jsonl").open("w", encoding="utf8") as log:
        for j, i in enumerate(ids):
            q = data.queries[i]
            systems = GEN["systems"].copy()
            rng.shuffle(systems)
            for system in systems:
                closed = system == "closed"
                method = (
                    "advanced"
                    if system in {"full", "compressed", "filtered"}
                    else system
                )
                start = perf_counter()
                chunks = [] if closed else engine.retrieve(q, method, GEN["k"])
                evidence = prepare(q, chunks, system)
                retrieved = perf_counter()
                result = answer(llm, q, evidence, closed)
                end = perf_counter()
                metrics = grade(
                    result, evidence, data.claims[i], data.sentences, closed
                )
                row = dict(
                    qid=i,
                    system=system,
                    gold=data.claims[i]["label"],
                    **result,
                    **metrics,
                    retrieval_ms=(retrieved - start) * 1000,
                    e2e_ms=(end - start) * 1000,
                    context=" ".join(c.id for c in chunks if c.doc in evidence),
                )
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
            print(j + 1, "of", len(ids), flush=True)
    save(rows, out / "generation_cases")
    frame = pd.DataFrame(rows)
    summary = frame.groupby("system").mean(numeric_only=True).loc[GEN["systems"]]
    summary["p95_ms"] = frame.groupby("system").e2e_ms.quantile(0.95)
    save(summary.reset_index().to_dict("records"), out / "generation_summary")
    print(summary.round(3))
    (out / "generation_stream.jsonl").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs"))
    evaluate(p.parse_args().out)
