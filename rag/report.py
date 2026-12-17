"""Regenerate the comparison panels and paired bootstrap tables from raw runs."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .stats import paired

INK = "#173346"
TEAL = "#037c77"
GOLD = "#b45328"
BLUE = "#376398"
LABELS = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid",
    "rerank": "Hybrid + CE",
    "rewrite": "Rewrite",
    "decompose": "Decompose",
    "multi": "Multi-query",
    "advanced": "Advanced",
    "closed": "No retrieval",
    "filtered": "+ filter",
    "compressed": "+ compress",
    "full": "+ both",
}


def chart(path, title, subtitle, labels, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 2.1 + len(labels) * 0.43))
    fig.subplots_adjust(
        left=0.19,
        right=0.97,
        top=1 - 1.25 / fig.get_figheight(),
        bottom=0.10,
        wspace=0.28,
    )
    fig.text(0.027, 0.94, title, fontsize=17, weight="bold", color=INK, va="top")
    fig.text(
        0.027,
        0.94 - 0.37 / fig.get_figheight(),
        subtitle,
        fontsize=10,
        color="#536776",
        va="top",
    )
    y = np.arange(len(labels))
    for j, (ax, (name, values, color, fmt)) in enumerate(zip(axes, panels)):
        ax.set_title(name, loc="left", fontsize=10, color=INK, weight="bold", pad=10)
        ax.set_yticks(
            y, labels if j == 0 else [""] * len(labels), color=INK, fontsize=10
        )
        ax.set_ylim(len(labels) - 0.5, -0.5)
        maximum = max(max(values) * 1.27, 0.0001)
        ax.set_xlim(0, maximum)
        ax.barh(y, values, height=0.48, color=color)
        for i, val in enumerate(values):
            ax.text(
                val + 0.02 * maximum,
                i,
                format(val, fmt),
                va="center",
                color=INK,
                fontsize=9,
            )
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=175, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def report(out):
    manifest = json.loads((out / "test_manifest.json").read_text())
    cfg = manifest["config"]
    seed = cfg["seed"]
    metric = f"ndcg@{cfg['k']}"
    raw = pd.read_csv(out / "test_cases.csv")
    prof = pd.read_csv(out / "dev_profiles.csv")
    systems = pd.read_csv(out / "test_summary.csv")
    if set(raw.qid.astype(str)) != set(manifest["ids"]):
        raise ValueError("Missing retrieval cases")
    scores = paired(raw, metric, "l6-sentence-hybrid", seed)
    rows = systems[systems.system.str.startswith("l6-sentence-")]
    chart(
        out / "retrieval.png",
        "Evidence retrieval on SciFact",
        f"{raw.qid.nunique()} test claims   /   Single-query inference   /   CE = cross-encoder",
        [LABELS[i.split("-")[-1]] for i in rows.system],
        [
            (f"nDCG @ {cfg['k']}", rows[metric], TEAL, ".3f"),
            ("Recall @ " + str(cfg["k"]), rows[f"recall@{cfg['k']}"], BLUE, ".3f"),
            ("Mean latency, ms", rows.ms, GOLD, ".1f"),
        ],
    )
    chart(
        out / "resources.png",
        "Index preparation",
        "Development run   /   Embedding stage excludes chunking   /   Vector memory excludes model and lexical index",
        [f"{m.upper()}   {c}" for m, c in zip(prof.model, prof.chunker)],
        [
            ("Embed or load, s", prof.embedding_s, TEAL, ".2f"),
            ("Warm read, ms", prof.warm_read_s * 1000, BLUE, ".0f"),
            ("Vector matrix, MiB", prof.vector_mib, GOLD, ".1f"),
        ],
    )
    if (out / "generation_cases.csv").is_file():
        gm = json.loads((out / "generation_manifest.json").read_text())
        if gm["config"] != cfg:
            raise ValueError("Mismatched experiment configurations")
        gen = pd.read_csv(out / "generation_cases.csv")
        if not set(gen.qid) <= set(raw.qid) or set(gen.qid.astype(str)) != set(
            gm["ids"]
        ):
            raise ValueError("Unexpected generation IDs")
        quality = pd.read_csv(out / "generation_summary.csv")
        scores = pd.concat(
            [scores, paired(gen, "correct", "hybrid", seed)], ignore_index=True
        )
        chart(
            out / "generation.png",
            "Claim verification with local generation",
            f"{cfg['generation']['model']}   /   {gen.qid.nunique()} matched claims   /   Last three rows modify Advanced",
            [LABELS[i] for i in quality.system],
            [
                ("Verdict accuracy", quality.correct, TEAL, ".1%"),
                ("Mean end-to-end, ms", quality.e2e_ms, BLUE, ".0f"),
                (
                    "Mean total tokens",
                    quality.input_tokens + quality.output_tokens,
                    GOLD,
                    ".0f",
                ),
            ],
        )
    scores.to_csv(out / "paired.csv", index=False)
    scores.to_json(out / "paired.json", orient="records", indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    report(parser.parse_args().out)
