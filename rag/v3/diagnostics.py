"""Post-hoc sensitivity analyses. Never used to choose a policy."""

from collections import defaultdict

from pathlib import Path
import argparse
import numpy as np
from rag.data import load
from rag.v2.splits import read
from .report import OUT, export, verify_hashes, seal
from .run import CONFIG
from .metrics import indicators


def components(data, ids):
    papers = defaultdict(list)
    parents = list(range(len(ids)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    for j, i in enumerate(ids):
        c = data.claims[i]
        for doc in set(
            map(str, [*c["cited_doc_ids"], *c["evidence"], *data.qrels["dev"][i]])
        ):
            papers[doc].append(j)
    for members in papers.values():
        for j in members:
            parents[root(j)] = root(members[0])
    groups = defaultdict(list)
    for j in range(len(ids)):
        groups[root(j)].append(j)
    return list(groups.values())


def sensitivity(data, groups, cfg):
    a, b = groups[cfg["reference"]], groups[cfg["primary"]]
    if [r["qid"] for r in a] != [r["qid"] for r in b]:
        raise ValueError("Unpaired records")
    clusters = components(data, [r["qid"] for r in a])
    rng = np.random.default_rng(cfg["seed"])
    draw = rng.integers(len(clusters), size=(cfg["resamples"], len(clusters)))

    def ratio(pair):
        nums, dens = ([int(mask[g].sum()) for g in clusters] for mask in pair)
        return np.array(nums)[draw].sum(1) / np.array(dens)[draw].sum(1)

    for metric, pair in indicators(a).items():
        delta = ratio(indicators(b)[metric]) - ratio(pair)
        low, high = np.percentile(delta, [2.5, 97.5])
        yield dict(
            metric=metric,
            clusters=len(clusters),
            largest=max(map(len, clusters)),
            delta_low=low,
            delta_high=high,
        )


def attrition(groups):
    for arm in ("baseline", "pair", "verified"):
        rows = groups[arm]
        total = len(rows)
        kept = sum(r["grounded"] for r in rows)
        failed = sum(
            r["pred"] in {"SUPPORT", "CONTRADICT"} and not r["grounded"] for r in rows
        )
        yield dict(
            arm=arm, grounded=kept, unsupported=failed, declined=total - kept - failed
        )


def chart(rows, path, groups):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.3))
    fig.subplots_adjust(top=0.68, bottom=0.27, left=0.21, right=0.96)
    color = "#152f43"
    fig.text(
        0.045,
        0.87,
        "Which answers did verification keep?",
        fontsize=18,
        weight="bold",
        color=color,
    )
    fig.text(
        0.045,
        0.776,
        "120 matched SciFact claims    /    Same Qwen2.5 7B output for each comparison",
        fontsize=11,
        color=color,
    )
    start = np.zeros(3)
    for col, name, shade, ink in [
        ("grounded", "Strictly grounded", "#087b68", "white"),
        ("unsupported", "Failed grounding check", "#b74c28", "white"),
        ("declined", "Abstained", "#dce5ef", color),
    ]:
        vals = np.array([r[col] for r in rows])
        ax.barh(range(3), vals, left=start, height=0.65, color=shade, label=name)
        for j, v in enumerate(vals):
            ax.text(
                start[j] + v / 2,
                j,
                str(v),
                ha="center",
                va="center",
                weight="bold",
                color=ink,
                fontsize=12,
            )
        start += vals
    ax.set_yticks(
        range(3),
        ["Phase 2 baseline", "Second citation only", "Full verifier"],
        color=color,
        fontsize=11,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 120)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10)
    ax.set_xticks([])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    baseline, primary = groups["baseline"], groups["verified"]
    gained = sum(
        new["grounded"] and not old["grounded"]
        for old, new in zip(baseline, primary, strict=True)
    )
    lost = sum(
        old["grounded"] and not new["grounded"]
        for old, new in zip(baseline, primary, strict=True)
    )
    valid = sum(bool(row["citation_valid"]) for row in primary)
    fig.text(
        0.045,
        0.048,
        f"The verifier recovered {gained} grounded answers and rejected {lost} others. {valid} retained answers used valid source IDs.",
        fontsize=10,
        color=color,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    folder = p.parse_args().out
    verify_hashes(folder)
    groups = defaultdict(list)
    for row in read(folder / "cases.json"):
        groups[row["arm"]].append(row)
    sensitivity_rows = list(sensitivity(load(), groups, read(CONFIG)))
    export(folder, "cluster_sensitivity", sensitivity_rows)
    rows = list(attrition(groups))
    chart(rows, folder / "coverage.png", groups)
    a, b = rows[0], rows[-1]
    n = a["grounded"] + a["unsupported"]
    k = b["grounded"] + b["unsupported"]
    print(
        "Expected grounded if randomly retaining",
        k,
        "of",
        n,
        "answers:",
        k * a["grounded"] / n,
    )
    seal(folder)
