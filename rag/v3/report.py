"""Produce or independently replay versioned tables from cached predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from rag.data import load
from rag.v2.splits import read, write
from rag.v2.compact import verbal_decode
from rag.v2.scoring import score, metrics, SUBSTANTIVE
from .split import SPLIT, allocate
from .run import CONFIG, CACHE, check, inputs
from .policy import ARMS, apply
from .metrics import bootstrap
from .controls import controls
from .evidence import candidates

OUT = Path("reports/v3")


def verify_hashes(folder):
    manifest = (folder / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        digest, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch {folder}/{name}")
    print(folder, len(manifest), "checksums intact")


def decode(r, ctx):
    if r["context"] != list(ctx):
        raise ValueError("Input context changed")
    out = verbal_decode(r["calls"][0]["content"] if ctx else "Unknown", ctx)
    if any(r[k] != out[k] for k in ["verdict", "references"]):
        raise ValueError("Response drift")
    if not ctx:
        out["status"] = "no_context"
    if out["references"]:
        ref = out["references"][0]
        if set(r["scores"]["pairs"]) != set(dict(candidates(ctx, ref))):
            raise ValueError("Pair mismatch")
    for group in r["scores"].values():
        for dist in group.values():
            if (
                set(dist) != {"SUPPORT", "CONTRADICT", "NEI"}
                or not np.isclose(sum(dist.values()), 1)
                or not all(0 <= v <= 1 for v in dist.values())
            ):
                raise ValueError("Invalid NLI distribution")
    return out


def case(data, i, ctx, answer):
    row = score(
        dict(qid=i, system="v3", context=ctx, calls=[], **answer), data, "window"
    )
    ann = {
        f"{d}:{j}"
        for d, groups in data.claims[i]["evidence"].items()
        for g in groups
        for j in g["sentences"]
    }
    row["all_refs_annotated"] = row["grounded"] and set(row["references"]) <= ann
    row["flagged"] = answer.get("flagged", [])
    for k in ("input_tokens", "output_tokens", "ms", "decode_s"):
        del row[k]
    return row


def tables(data, rankings, traces):
    cfg = read(CONFIG)
    groups = {arm: [] for arm in ARMS}
    synthetic = {r["qid"]: r for r in controls()}
    stress = []
    for r, (i, q, ctx) in zip(traces, inputs(data, rankings), strict=True):
        if r["qid"] != i:
            raise ValueError("Trace order")
        base = decode(r, ctx)
        for arm in ARMS:
            a = apply(q, ctx, base, r["scores"], arm, cfg)
            if i in synthetic:
                control = synthetic[i]
                stress.append(
                    dict(
                        arm=arm,
                        qid=i,
                        kind=control["kind"],
                        order=control["order"],
                        gold=control["gold"],
                        pred=a["verdict"],
                        status=a["status"],
                        references=a["references"],
                        flagged=a.get("flagged", []),
                    )
                )
            else:
                groups[arm].append(case(data, i, ctx, a))
    summary = []
    classes = []
    for arm, rows in groups.items():
        m = metrics(rows)
        summary.append(
            dict(
                arm=arm,
                n=len(rows),
                macro_f1=m["macro_f1"],
                valid=m["valid"],
                answers=sum(x["pred"] in SUBSTANTIVE for x in rows),
                grounded=sum(x["grounded"] for x in rows),
                paired=sum(x["status"] == "paired" for x in rows),
                vetoes=sum(x["status"] == "unverified" for x in rows),
                conflicts=sum(x["status"] == "conflict" for x in rows),
                correct_abstention=m["correct_abstention"],
                citation_completeness=m["citation_complete"],
            )
        )
        classes.extend(
            dict(arm=arm, label=g, **v, **m["confusion"][g])
            for g, v in m["per_class"].items()
        )
    controls_table = []
    for arm in ARMS:
        for kind in sorted({r["kind"] for r in stress}):
            subset = [r for r in stress if r["arm"] == arm and r["kind"] == kind]
            controls_table.append(
                dict(
                    arm=arm,
                    kind=kind,
                    n=len(subset),
                    correct=sum(r["gold"] == r["pred"] for r in subset),
                    abstained=sum(r["pred"] == "NEI" for r in subset),
                    flagged=sum(r["status"] == "conflict" for r in subset),
                    order_flips=sum(
                        a["pred"] != b["pred"]
                        for a, b in zip(subset[::2], subset[1::2], strict=True)
                    ),
                )
            )
    public = traces[: len(rankings)]
    costs = [
        dict(
            qid=t["qid"],
            retrieval_ms=rankings[t["qid"]]["ms"],
            llm_ms=sum(c["ms"] for c in t["calls"]),
            verification_ms=t["verification_ms"],
            tokens=sum(c["input"] + c["output"] for c in t["calls"]),
        )
        for t in public
    ]
    return dict(
        summary=summary,
        intervals=list(bootstrap(groups, cfg)),
        classes=classes,
        cases=[dict(arm=k, **r) for k, v in groups.items() for r in v],
        controls=controls_table,
        synthetic_cases=stress,
        costs=costs,
    )


def export(folder, name, rows):
    write(folder / (name + ".json"), rows)
    with (folder / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (dict, list)) else v
                    for k, v in r.items()
                }
            )


def report(folder, replay):
    check()
    data = load()
    if allocate(data) != read(SPLIT):
        raise ValueError("Split drift")
    for p in (Path("reports"), Path("reports/v2")):
        verify_hashes(p)
    if replay:
        verify_hashes(folder)
    elif folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    source = folder if replay else CACHE
    rankings = read(source / "rankings.json")
    traces = read(source / "traces.json")
    results = tables(data, rankings, traces)
    if replay:
        if (folder / "cluster_sensitivity.json").exists():
            from .diagnostics import sensitivity

            groups = {
                arm: [r for r in results["cases"] if r["arm"] == arm] for arm in ARMS
            }
            results["cluster_sensitivity"] = list(
                sensitivity(data, groups, read(CONFIG))
            )
        for name, rows in results.items():
            if read(folder / (name + ".json")) != rows:
                raise ValueError("Score drift " + name)
        print(
            "Replayed",
            len(traces),
            "generations",
            len(results["cases"]),
            "public decisions",
            len(results["synthetic_cases"]),
            "synthetic decisions",
        )
        return
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "rankings.json", rankings)
    write(folder / "traces.json", traces)
    for name, rows in results.items():
        export(folder, name, rows)
    seal(folder)


def seal(folder):
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.name != "SHA256SUMS"
    )
    (folder / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report(args.out, args.replay)
