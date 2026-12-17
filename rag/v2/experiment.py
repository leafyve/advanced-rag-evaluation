"""Controlled prompt and evidence ablations, all paired by claim ID."""

import argparse
from rag.data import load
from .context import Windows
from .splits import read, ROOT
from .runtime import Local, capture
from .prompts import infer
from .compact import compact

# (prompt, evidence, ranker)
GRID = {
    p: (p, "window", "hybrid")
    for p in ["direct", "few", "extract", "verify", "decompose"]
}
GRID.update(
    {
        m: ("direct", m, "hybrid")
        for m in ["oracle", "irrelevant", "incomplete", "short", "chunk"]
    }
)
GRID["verbal"] = ("verbal", "window", "hybrid")
GRID["samechunk"] = ("verbal", "chunk", "hybrid")
GRID["compact"] = ("compact", "window", "hybrid")
GRID["closed"] = ("closed", "closed", "hybrid")
GRID.update({m: ("direct", "window", m) for m in ["rewrite", "hop"]})
GRID["subqueries"] = ("direct", "window", "decompose")


def inputs(selector, stage, system):
    method, mode, ranker = GRID[system]
    hits = read(ROOT / f"{stage}-{ranker}.json")
    for i in read("configs/v2-split.json")[stage]:
        q = selector.data.queries[i]
        context = (
            selector.diagnostic(i, mode)
            if mode in {"oracle", "irrelevant", "incomplete"}
            else selector.select(q, hits[i]["chunks"], mode)
        )
        yield i, q, context


def records(selector, stage, system, client):
    for i, q, ctx in inputs(selector, stage, system):
        client.calls.clear()
        result = (
            compact(client, q, ctx, GRID[system][0] == "verbal")
            if GRID[system][0] in {"compact", "verbal"}
            else infer(client, q, ctx, GRID[system][0])
        )
        yield dict(
            qid=i,
            model=client.name,
            system=system,
            context=ctx,
            calls=client.calls,
            **result,
        )


def run(stage, model, systems):
    client = Local(model)
    selector = Windows(load())
    try:
        for system in systems:
            capture(
                f"{model}-{system}",
                stage,
                records(selector, stage, system, client),
                client,
            )
    finally:
        client.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["3b", "4b", "7b"])
    parser.add_argument("systems", nargs="+", choices=[*GRID, "all"])
    args = parser.parse_args()
    run("dev", args.model, list(GRID) if args.systems == ["all"] else args.systems)
