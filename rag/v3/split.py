"""Allocate claims before inference. Previously scored claims are development only."""

import random
import re
from collections import Counter
from rag.data import load, dev_ids
from rag.v2.splits import read, write
from pathlib import Path

SPLIT = Path("configs/v3-split.json")
SEED = 3107


def allocate(data):
    dev = read("configs/v2-split.json")["final"]
    used = set(
        dev
        + read("reports/dev_manifest.json")["ids"]
        + read("reports/test_manifest.json")["ids"]
    )
    used.add(dev_ids(data.queries, data.qrels["dev"], data.qrels["test"])[0])

    def papers(i):
        c = data.claims[i]
        return set(
            map(
                str,
                [
                    *c["cited_doc_ids"],
                    *c["evidence"],
                    *data.qrels["dev"].get(i, data.qrels["test"].get(i, {})),
                ],
            )
        )

    def norm(i):
        return " ".join(re.findall(r"\w+", data.queries[i].casefold()))

    prior = set.union(*map(papers, used))
    seen = set(map(norm, used))
    pool = []
    for i in sorted(data.qrels["dev"]):
        if i in used or norm(i) in seen or prior & papers(i):
            continue
        seen.add(norm(i))
        pool.append(i)
    rng = random.Random(SEED)
    final = []
    for label, n in [("SUPPORT", 49), ("CONTRADICT", 22), ("NEI", 49)]:
        final += rng.sample([i for i in pool if data.claims[i]["label"] == label], n)
    rng.shuffle(final)
    if set(final) & used or set.union(*map(papers, final)) & prior:
        raise ValueError("Historical overlap")
    return dict(
        dev=dev,
        final=final,
        seed=SEED,
        available=dict(Counter(data.claims[i]["label"] for i in pool)),
    )


if __name__ == "__main__":
    split = allocate(load())
    if SPLIT.exists() and read(SPLIT) != split:
        raise ValueError("Split drift")
    if not SPLIT.exists():
        write(SPLIT, split)
    print(split["available"], len(split["final"]))
