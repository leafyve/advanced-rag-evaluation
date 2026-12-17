"""Run the unmodified Phase 1 hybrid verification path on matched cases."""

from rag.data import load
from rag.generation import prepare, answer
from rag.chunks import Chunk
from .splits import read, ROOT
from .runtime import Local, capture


def records(data, stage, client):
    material = read(ROOT / f"{stage}-hybrid.json")
    for i, h in material.items():
        q = data.queries[i]
        context = prepare(q, [Chunk(**c) for c in h["chunks"]], "hybrid")
        client.calls.clear()
        result = answer(client, q, context)
        yield dict(
            qid=i,
            model=client.name,
            system="legacy",
            context=context,
            calls=client.calls,
            **result,
        )


if __name__ == "__main__":
    data = load()
    client = Local("3b")
    for stage in ["dev", "final"]:
        capture("legacy", stage, records(data, stage, client), client)
    client.release()
