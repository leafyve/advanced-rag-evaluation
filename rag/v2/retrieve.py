"""Materialize retrieval independently of the generator. No labels are read by ranking."""

import argparse
from dataclasses import asdict
from time import perf_counter
from rag.data import load
from rag.evaluate import build, setup
from rag.search import fusion
from .splits import read, write, ROOT


def retrieve(engine, q, method):
    if method != "hop":
        return engine.retrieve(q, method, 3)
    first = engine.retrieve(q, "hybrid", 6)
    if not first:
        return []
    # Expand from the title of the leading paper and fuse a second search.
    second = engine.retrieve(q + " " + first[0].text.splitlines()[0], "hybrid", 6)
    lookup = {c.doc: c for c in second + first}
    order = fusion([[c.doc for c in group] for group in (first, second)], 60)
    return [lookup[d] for d in order[:3]]


def materialize(stage):
    setup()
    data = load()
    ids = read("configs/v2-split.json")[stage]
    engine = build(data)
    for method in (
        ["hybrid", "rewrite", "decompose", "hop"] if stage == "dev" else ["hybrid"]
    ):
        rows = {}
        for i in ids:
            t = perf_counter()
            hits = retrieve(engine, data.queries[i], method)
            rows[i] = dict(
                chunks=[asdict(c) for c in hits], ms=1000 * (perf_counter() - t)
            )
        write(ROOT / f"{stage}-{method}.json", rows)
        print(stage, method, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "final"])
    materialize(parser.parse_args().stage)
