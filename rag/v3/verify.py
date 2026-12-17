"""Run one local claim with the frozen verifier and exact evidence links."""

import argparse
import json
from rag.data import load
from rag.chunks import split
from rag.models import Encoder
from rag.search import Search
from rag.v2.context import Windows
from rag.v2.compact import compact
from rag.v2.runtime import Local
from rag.v2.splits import read
from .run import CONFIG, check
from .nli import Examiner
from .policy import apply
from .evidence import assess


def verify(q):
    check()
    cfg = read(CONFIG)
    data = load()
    search = Search(split(data.docs, "sentence", 96, 16), Encoder("l6"))
    docs = [{"doc": h.doc} for h in search.retrieve(q, "hybrid", 3)]
    ctx = Windows(data).select(q, docs, "window")
    del search
    client = Local(cfg["model"])
    try:
        base = compact(client, q, ctx, True)
    finally:
        client.release()
    if not base["references"]:
        return base
    scores = assess(Examiner(), q, ctx, base)
    result = apply(q, ctx, base, scores, cfg["primary"], cfg)
    if result["status"] == "conflict":
        result["explanation"] = (
            "Opposing results in separate sources. Evidence remains unresolved."
        )
    return {**result, "review_excerpts": {k: ctx[k] for k in result.get("flagged", [])}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("claim")
    print(json.dumps(verify(parser.parse_args().claim), indent=2))
