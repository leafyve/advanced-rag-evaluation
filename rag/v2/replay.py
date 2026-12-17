"""Check published metrics and regenerate the human worksheet without a GPU or LLM."""

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import math
import argparse
import random
from rag.data import load
from rag.chunks import split
from rag.generation import validate as original_validate
from .compact import verbal_decode
from .runtime import parse
from .splits import ROOT, read, split_ids, SEED
from .scoring import score, metrics, comparison, risk, categories
from .final import locked
from .judge import rubric
from .context import Windows


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit(out):
    spec = locked()
    files = (out / "SHA256SUMS").read_text().splitlines()
    for line in files:
        digest, name = line.split()
        check(hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name)
    data = load()
    ids = split_ids(data)
    check(ids == read("configs/v2-split.json"), "Split mismatch")
    chunks = {c.id: c for c in split(data.docs, "sentence", 96, 16)}
    selector = Windows(data)
    lookup = defaultdict(list)
    contexts = {}
    rankings = {
        r["qid"]: r["chunks"]
        for r in read(out / "hybrid_spans.json")
        if r["stage"] == "final"
    }
    for row in read(out / "final_cases.json"):
        key = row["system"]
        qid = row["qid"]
        if key == "legacy":
            spans = [chunks[k] for k in rankings[qid]]
            from rag.generation import prepare

            ctx = prepare(data.queries[qid], spans, "hybrid")
            raw = (
                original_validate(parse(row["raw"][0]), ctx)
                if ctx
                else dict(label="NEI", source="", status="no_context")
            )
        else:
            ctx = selector.select(
                data.queries[qid],
                [{"doc": chunks[k].doc} for k in rankings[qid]],
                "window",
            )
            raw = (
                verbal_decode(row["raw"][0], ctx)
                if ctx
                else {**verbal_decode("Unknown", ctx), "status": "no_context"}
            )
        check(list(ctx) == row["context"], "Evidence drift")
        got = score(
            dict(qid=qid, system=key, context=ctx, calls=[], **raw), data, row["mode"]
        )
        for k in [
            "pred",
            "gold",
            "status",
            "references",
            "confidence",
            "has_paper",
            "multi",
            "citation_valid",
            "citation_correct",
            "grounded",
            "complete_context",
            "category",
        ]:
            check(got[k] == row[k], f"{key}/{qid}/{k}")
        lookup[key].append(row)
        contexts[key, qid] = ctx
    expected_names = {"legacy", *[m + "-" + spec["method"] for m in spec["models"]]}
    check(set(lookup) == expected_names, "Unexpected systems")
    per_class = read(out / "final_per_class.json")
    errors = read(out / "final_errors.json")
    curves = read(out / "final_risk.json")
    for key, rows in lookup.items():
        check([r["qid"] for r in rows] == ids["final"], "Unpaired system")
        result = metrics(rows)
        expected = [
            dict(system=key, label=g, **vals, **result["confusion"][g])
            for g, vals in result["per_class"].items()
        ]
        check(
            expected == [r for r in per_class if r["system"] == key],
            "Class score drift",
        )
        check(
            [dict(system=key, **r) for r in risk(rows)]
            == [r for r in curves if r["system"] == key],
            "Risk drift",
        )
        counts = next(r for r in errors if r["system"] == key)
        check(
            categories(rows)
            == {k: v for k, v in counts.items() if k != "system" and v},
            "Error drift",
        )
    total_responses = sum(map(len, lookup.values()))
    train = read("reports/dev_manifest.json")["ids"]
    majority = Counter(data.claims[i]["label"] for i in train).most_common(1)[0][0]
    for base, label in [("majority_" + majority, majority), ("abstain", "NEI")]:
        lookup[base] = [
            dict(
                qid=i,
                gold=data.claims[i]["label"],
                pred=label,
                confidence=None,
                grounded=None,
                citation_valid=None,
                citation_correct=None,
            )
            for i in ids["final"]
        ]
    summaries = read(out / "final_summary.json")
    check(
        Counter(r["system"] for r in summaries) == Counter(lookup.keys()),
        "Missing or repeated summary",
    )
    for row in summaries:
        name = row["system"]
        check([r["qid"] for r in lookup[name]] == ids["final"], "Unpaired system")
        result = metrics(lookup[name])
        for k, value in result.items():
            if k in {"per_class", "confusion"}:
                continue
            check(value == row[k] or math.isclose(value, row[k]), f"{name} {k}")
    for row in read(out / "final_paired.json"):
        expected = comparison(
            lookup[row["system"]], lookup[row["reference"]], row["metric"]
        )
        check(all(row[k] == v for k, v in expected.items()), "Paired score drift")
    # Sensitivity to scoring malformed outputs as NEI as Phase 1 did.
    old = [
        dict(r, pred="NEI") if r["pred"] == "INVALID" else r for r in lookup["legacy"]
    ]
    print("Legacy fallback accuracy", metrics(old)["accuracy"])
    for model in spec["models"]:
        print(
            "Sensitivity", model, comparison(lookup[model + "-" + spec["method"]], old)
        )
    backend_rows = read(out / "backend_cases.json")
    ranked = {
        name: [(r["qid"], r["ranking"]) for r in backend_rows if r["backend"] == name]
        for name in ["faiss", "qdrant"]
    }
    for hits in ranked.values():
        check([i for i, _ in hits] == train, "Backend query mismatch")
    print(
        "Identical backend rankings",
        sum(a == b for a, b in zip(*ranked.values(), strict=True)),
    )
    rng = random.Random(SEED)
    expected_reviews = []
    for m in spec["models"]:
        answers = [
            r["qid"] for r in lookup[m + "-" + spec["method"]] if r["references"]
        ]
        expected_reviews.extend(
            (m, i) for i in rng.sample(answers, min(8, len(answers)))
        )
    reviews = read(out / "judge.json")
    check(
        [(r["model"], r["qid"]) for r in reviews] == expected_reviews,
        "Missing or unexpected judge sample",
    )
    print(
        "Judge records",
        len(reviews),
        "invalid",
        sum(r["supported"] is None for r in reviews),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    # Keep any assessments in review.csv untouched during offline replay.
    with (ROOT / "review-template.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "qid",
                "claim",
                "decision",
                "citation",
                "text",
                "entity",
                "direction",
                "sufficient",
                "notes",
            ]
        )
        for r in reviews:
            check(
                rubric(parse(r["raw"]["content"])) is r["supported"],
                "Invalid judge audit",
            )
            i = r["qid"]
            key = r["model"] + "-verbal"
            case = next(c for c in lookup[key] if c["qid"] == i)
            check(case["references"] == r["references"], "Wrong evidence")
            excerpts = " ".join(contexts[key, i][k] for k in r["references"])
            w.writerow(
                [
                    r["review_id"],
                    i,
                    data.queries[i],
                    case["pred"],
                    " ".join(r["references"]),
                    excerpts,
                    "",
                    "",
                    "",
                    "",
                ]
            )
    print(
        "Verified",
        len(files),
        "checksums and",
        total_responses,
        "final responses",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("reports/v2"))
    audit(p.parse_args().out)
