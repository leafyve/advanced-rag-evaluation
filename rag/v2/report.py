"""Recompute all tables from unrounded archived predictions without model inference."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pandas as pd
from rag.data import load
from .splits import read, write, ROOT, split_ids
from .runtime import logs
from .experiment import GRID, inputs
from .context import Windows
from .scoring import score, metrics, categories, risk, comparison
from .final import locked
from .judge import rubric
from .runtime import parse

OUT = Path("reports/v2")


def export(path, records):
    write(path.with_suffix(".json"), records)
    flat = []
    for r in records:
        flat.append(
            {
                k: json.dumps(v, ensure_ascii=False)
                if isinstance(v, (dict, list))
                else v
                for k, v in r.items()
            }
        )
    pd.DataFrame(flat).to_csv(path.with_suffix(".csv"), index=False)


def baseline(ids, data, label):
    return [
        dict(
            qid=i,
            gold=data.claims[i]["label"],
            pred=label,
            confidence=None,
            grounded=None,
            citation_valid=None,
            citation_correct=None,
        )
        for i in ids
    ]


def stage_report(data, stage, partial=False):
    spec = locked()
    ids = read("configs/v2-split.json")[stage]
    folder = ROOT / stage
    files = sorted(folder.glob("*.jsonl"))
    if not partial:
        expected = {
            "legacy",
            *(
                [f"{m}-{spec['method']}" for m in spec["models"]]
                if stage == "final"
                else ["3b-direct", *[f"4b-{name}" for name in GRID]]
            ),
        }
        if {f.stem for f in files} != expected:
            raise ValueError("Missing or unexpected runs")
    selector = Windows(data)
    groups = {}
    profiles = {}
    cases = []
    risks = []
    for path in files:
        name = path.stem
        rows = logs(path)
        if partial and (
            not path.with_suffix(".profile").exists() or len(rows) != len(ids)
        ):
            continue
        if [r["qid"] for r in rows] != ids:
            raise ValueError(f"Missing or reordered cases in {name}")
        system = rows[0]["system"]
        mode = "chunk" if name == "legacy" else GRID[system][1]
        if stage == "final" and system not in {"legacy", spec["method"]}:
            raise ValueError("Wrong final prompt")
        if name != "legacy":
            reconstructed = inputs(selector, stage, system)
            for r, (qid, _, ctx) in zip(rows, reconstructed, strict=True):
                if (
                    r["context"] != ctx
                    or r["qid"] != qid
                    or name != r["model"] + "-" + r["system"]
                ):
                    raise ValueError("Evidence or model drift")
        profiles[name] = read(path.with_suffix(".profile"))
        scored = groups[name] = [score(r, data, mode) for r in rows]
        for r, s in zip(rows, scored, strict=True):
            cases.append(
                dict(
                    system=name,
                    **s,
                    raw=[c["content"] for c in r["calls"]],
                    finished=[c["stop"] for c in r["calls"]],
                )
            )
        risks.extend(dict(system=name, **p) for p in risk(scored))
    train = read("reports/dev_manifest.json")["ids"]
    mode = Counter(data.claims[i]["label"] for i in train).most_common(1)[0][0]
    groups["abstain"] = baseline(ids, data, "NEI")
    groups["majority_" + mode] = baseline(ids, data, mode)
    summaries = []
    per_class = []
    errors = []
    paired = []
    for name, rows in groups.items():
        result = metrics(rows)
        for label, m in result.pop("per_class").items():
            per_class.append(
                dict(system=name, label=label, **m, **result["confusion"][label])
            )
        result.pop("confusion")
        if name in profiles:
            errors.append(dict(system=name, **categories(rows)))
            if stage == "dev":
                result["negative_control_abstention"] = (
                    sum(r["pred"] == "NEI" for r in rows) / len(rows)
                    if name in {"4b-irrelevant", "4b-incomplete"}
                    else None
                )
        summaries.append(dict(system=name, **result, **profiles.get(name, {})))
        for base in (
            ["legacy", "4b-direct"]
            if stage == "dev"
            else ["legacy", "3b-" + spec["method"]]
        ):
            if name == base or base not in groups:
                continue
            paired.append(
                dict(system=name, reference=base, **comparison(rows, groups[base]))
            )
            if result["correct_and_grounded"] is not None:
                paired.append(
                    dict(
                        system=name,
                        reference=base,
                        **comparison(rows, groups[base], "grounded"),
                    )
                )
    if partial:
        print(
            pd.DataFrame(summaries)[
                [
                    "system",
                    "n",
                    "accuracy",
                    "coverage",
                    "correct_and_grounded",
                    "false_abstention",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
        return
    labels = sorted(set().union(*(e.keys() for e in errors)))
    for kind, records in [
        ("summary", summaries),
        ("per_class", per_class),
        ("cases", cases),
        ("risk", risks),
        ("paired", paired),
        ("errors", [{k: r.get(k, 0) for k in labels} for r in errors]),
    ]:
        export(OUT / (stage + "_" + kind), records)
    print(stage, len(cases), "records", len(summaries), "systems and baselines")


def controls_report(data):
    ids = read("configs/v2-split.json")["dev"]
    cases = []
    summary = []
    reference = [score(r, data, "chunk") for r in logs(ROOT / "dev" / "legacy.jsonl")]
    for name in ["oracle", "closed", "irrelevant", "incomplete", "direct"]:
        rows = logs(ROOT / "legacy_controls" / (name + ".jsonl"))
        if [r["qid"] for r in rows] != ids:
            raise ValueError("Incomplete controls")
        scored = [score(r, data, name) for r in rows]
        for row, raw in zip(scored, rows):
            cases.append(
                dict(system=name, **row, raw=[c["content"] for c in raw["calls"]])
            )
        m = metrics(scored)
        summary.append(
            dict(
                system=name,
                **m,
                paired_vs_legacy=comparison(scored, reference),
                errors=categories(scored),
                **read(ROOT / "legacy_controls" / (name + ".profile")),
            )
        )
    export(OUT / "legacy_controls", summary)
    export(OUT / "legacy_control_cases", cases)


def audit():
    spans = []
    for stage in ("dev", "final"):
        for i, r in read(ROOT / f"{stage}-hybrid.json").items():
            spans.append(
                dict(
                    stage=stage,
                    qid=i,
                    ms=r["ms"],
                    chunks=[f"{c['doc']}:{c['start']}-{c['end']}" for c in r["chunks"]],
                )
            )
    export(OUT / "hybrid_spans", spans)
    cases = logs(ROOT / "judge.jsonl")
    for row in cases:
        if rubric(parse(row["raw"]["content"])) is not row["supported"]:
            raise ValueError("Judge drift")
    export(OUT / "judge", cases)
    controls = logs(ROOT / "controls" / "stress.jsonl")
    if len(controls) != 18:
        raise ValueError("Missing controls")
    export(OUT / "synthetic", controls)
    by_backend = [read(ROOT / (name + ".json")) for name in ("faiss", "qdrant")]
    export(OUT / "backends", [run["summary"] for run in by_backend])
    export(
        OUT / "backend_cases",
        [
            dict(backend=run["summary"]["backend"], **row)
            for run in by_backend
            for row in run["rows"]
        ],
    )


def checksums():
    files = sorted(p for p in OUT.iterdir() if p.suffix in {".csv", ".json", ".png"})
    (OUT / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview-dev", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    if split_ids(data) != read("configs/v2-split.json"):
        raise ValueError("Split drift")
    stage_report(data, "dev", args.preview_dev)
    if not args.preview_dev:
        stage_report(data, "final")
        controls_report(data)
        audit()
        from .plots import draw

        draw(OUT)
        checksums()
