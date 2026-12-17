"""Separate missing context from errors after annotated evidence reached the model."""

import json
import argparse
from pathlib import Path
import pandas as pd
from .data import load
from .chunks import split
from .download import CONFIG
from .generation import prepare, grade, GEN


def diagnose(out):
    data = load()
    chunks = {c.id: c for c in split(data.docs, "sentence", **CONFIG["chunk"])}
    cases = json.loads((out / "generation_cases.json").read_text(encoding="utf8"))
    result = []
    for row in cases:
        qid = row["qid"]
        system = row["system"]
        ref = data.claims[qid]
        if system == "closed" or ref["label"] == "NEI":
            continue
        context = prepare(
            data.queries[qid], [chunks[i] for i in row["context"].split()], system
        )
        # Counterfactual coverage only. This oracle never runs in retrieval or generation.
        complete = any(
            grade(dict(label=ref["label"], source=d), context, ref, data.sentences)[
                "faithfulness"
            ]
            for d in context
        )
        paper = bool(set(context) & set(ref["evidence"]))
        result.append(
            dict(
                system=system,
                answerable=1,
                missing_paper=int(not paper),
                partial_only=int(paper and not complete),
                complete=int(complete),
                abstained_with_complete=int(complete and not row["answered"]),
                unsupported_with_complete=int(
                    complete and row["answered"] and not row["faithfulness"]
                ),
                grounded=int(bool(row["faithfulness"])),
            )
        )
    counts = (
        pd.DataFrame(result)
        .groupby("system")
        .sum()
        .loc[[m for m in GEN["systems"] if m != "closed"]]
    )
    if not (
        (
            counts.missing_paper + counts.partial_only + counts.complete
            == counts.answerable
        )
        & (
            counts.abstained_with_complete
            + counts.unsupported_with_complete
            + counts.grounded
            == counts.complete
        )
    ).all():
        raise ValueError("Evidence partition is inconsistent")
    counts.to_csv(out / "evidence_flow.csv")
    counts.reset_index().to_json(out / "evidence_flow.json", orient="records", indent=2)
    print(counts.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs"))
    diagnose(p.parse_args().out)
