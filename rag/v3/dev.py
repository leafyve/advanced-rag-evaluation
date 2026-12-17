"""Reproduce threshold selection on Phase 2 cases only."""

from rag.data import load
from rag.v2.splits import read, write
from rag.v2.compact import verbal_decode
from rag.v2.scoring import metrics, SUBSTANTIVE
from .run import CACHE, CONFIG, check
from .nli import Examiner
from .evidence import assess
from .policy import apply, ARMS
from .report import case, export
from .split import SPLIT


def development():
    check()
    data = load()
    path = CACHE / "dev-scores.json"
    rows = [
        r for r in read("reports/v2/final_cases.json") if r["system"] == "7b-verbal"
    ]
    if [r["qid"] for r in rows] != read(SPLIT)["dev"]:
        raise ValueError("Development split drift")

    def inputs(r):
        ctx = {}
        for k in r["context"]:
            doc, j = k.split(":")
            ctx[k] = data.sentences[doc][int(j)]
        return r["qid"], ctx, verbal_decode(r["raw"][0], ctx)

    records = [inputs(r) for r in rows]
    if not path.exists():
        examiner = Examiner()
        write(
            path,
            {
                i: assess(examiner, data.queries[i], ctx, base)
                for i, ctx, base in records
            },
        )
    scores = read(path)
    cfg = read(CONFIG)
    for arm in ARMS:
        grid = (
            [0.01, 0.03, 0.05, 0.08, 0.10, 0.30, 0.50, 0.70, 0.90]
            if arm in ("gate", "verified")
            else [cfg["min_score"]]
        )
        for threshold in grid:
            results = []
            for i, ctx, base in records:
                a = apply(
                    data.queries[i],
                    ctx,
                    base,
                    scores[i],
                    arm,
                    dict(cfg, min_score=threshold),
                )
                results.append(case(data, i, ctx, a))
            m = metrics(results)
            yield dict(
                arm=arm,
                threshold=threshold,
                accuracy=m["accuracy"],
                groundedness=m["groundedness"],
                coverage=m["coverage"],
                grounded=sum(r["grounded"] for r in results),
                unsupported=sum(
                    r["pred"] in SUBSTANTIVE and not r["grounded"] for r in results
                ),
            )


if __name__ == "__main__":
    export(CACHE, "development", list(development()))
