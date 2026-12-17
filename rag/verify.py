"""Verify one scientific claim against SciFact, returning auditable source spans."""

import argparse
import json
from .benchmark import setup
from .data import load
from .evaluate import build
from .generation import answer, prepare, provider, GEN


def verify(claim, system, k):
    setup()
    engine = build(load())
    method = "advanced" if system in {"filtered", "compressed", "full"} else system
    chunks = engine.retrieve(claim, method, k)
    evidence = prepare(claim, chunks, system)
    result = answer(provider(), claim, evidence)
    cited = next((c for c in chunks if c.doc == result["source"]), None)
    return {
        **result,
        "chunk": cited.id if cited else None,
        "passage": evidence.get(result["source"]),
        "retrieved": [c.id for c in chunks],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("claim")
    p.add_argument(
        "--system",
        choices=[s for s in GEN["systems"] if s != "closed"],
        default="hybrid",
    )
    p.add_argument("-k", type=int, default=GEN["k"])
    a = p.parse_args()
    print(json.dumps(verify(a.claim, a.system, a.k), indent=2))
