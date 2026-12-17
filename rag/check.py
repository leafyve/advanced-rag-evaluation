"""Replay scoring from recorded rankings and LLM outputs without inference."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load
from .download import CONFIG as cfg
from .metrics import retrieval
from .chunks import split
from .generation import GEN, prepare, grade


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def verify(out):
    data = load()
    spans = {c.id: c for c in split(data.docs, "sentence", **cfg["chunk"])}
    for stage in ["dev", "test", "generation"]:
        meta = json.loads((out / (stage + "_manifest.json")).read_text())
        require(meta["config"] == cfg, "Configuration drift")
        cases = json.loads((out / (stage + "_cases.json")).read_text(encoding="utf8"))
        summary = pd.read_csv(out / (stage + "_summary.csv")).set_index("system")
        grouped = pd.DataFrame(cases).groupby("system")
        require(set(grouped.groups) == set(summary.index), "System mismatch")
        for name, group in grouped:
            require(
                len(group) == len(set(group.qid))
                and set(group.qid) == set(meta["ids"]),
                name,
            )
            for metric in summary.columns:
                expected = (
                    group[metric].mean()
                    if metric != "p95_ms"
                    else group["e2e_ms" if stage == "generation" else "ms"].quantile(
                        0.95
                    )
                )
                require(
                    np.isclose(expected, summary.loc[name, metric], equal_nan=True),
                    f"{name} {metric}",
                )
        for row in cases:
            i = row["qid"]
            if stage == "generation":
                require(
                    i in data.qrels["test"] and row["gold"] == data.claims[i]["label"],
                    i,
                )
                evidence = prepare(
                    data.queries[i],
                    [spans[s] for s in row["context"].split()],
                    row["system"],
                )
                closed = row["system"] == "closed"
                require(len(evidence) <= GEN["k"] and (not closed or not evidence), i)
                if row["answered"] and not closed:
                    require(row["source"] in evidence, i)
                expected = grade(row, evidence, data.claims[i], data.sentences, closed)
            else:
                docs = [s.split(":")[0] for s in row["ranking"].split()]
                require(len(docs) == len(set(docs)) <= cfg["k"], i)
                expected = {}
                for k in {1, 5, cfg["k"]}:
                    if k <= cfg["k"]:
                        expected.update(
                            {
                                f"{m}@{k}": v
                                for m, v in retrieval(
                                    docs, data.qrels[stage][i], k
                                ).items()
                            }
                        )
            for metric, v in expected.items():
                require(
                    row[metric] == v if v is None else np.isclose(row[metric], v),
                    f"{i} {metric}",
                )
        print(f"{stage} verified {len(cases)} cases and {len(summary)} summaries")


def checksums(out):
    files = sorted(f for f in out.iterdir() if f.suffix in {".json", ".csv", ".png"})
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--hash", action="store_true")
    args = parser.parse_args()
    verify(args.out)
    if args.hash:
        checksums(args.out)
