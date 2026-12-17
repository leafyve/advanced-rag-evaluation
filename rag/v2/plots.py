"""Publication figures from the versioned CSV files."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

INK = "#172d43"
COLORS = ["#6c7685", "#c65829", "#067964", "#3c5d9c"]


def draw(out):
    df = pd.read_csv(out / "final_summary.csv").set_index("system")
    order = ["legacy"] + [
        next(n for n in df.index if n.startswith(m)) for m in ["3b", "4b", "7b"]
    ]
    names = ["Original 3B", "Revised 3B", "Revised 4B", "Revised 7B"]
    risks = pd.read_csv(out / "final_risk.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(top=0.72, bottom=0.21, left=0.13, right=0.96, wspace=0.43)
    fig.text(
        0.035,
        0.928,
        "How much of the benchmark did each model answer?",
        color=INK,
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.035,
        0.863,
        "120 matched claims   /   Accuracy includes correct abstentions   /   Bars show 95% paired-sample bootstrap intervals",
        fontsize=10,
        color=INK,
    )
    for j, (name, label, color) in enumerate(zip(order, names, COLORS)):
        row = df.loc[name]
        ax.errorbar(
            row.accuracy,
            j,
            xerr=[[row.accuracy - row.low], [row.high - row.accuracy]],
            fmt="o",
            ms=9,
            color=color,
            capsize=5,
            lw=2,
        )
        ax.text(row.high + 0.025, j, f"{row.accuracy:.1%}", va="center", color=INK)
        points = risks[risks.system == name].sort_values("coverage")
        if points.empty:
            bx.scatter(
                row.coverage, 1 - row.selective_accuracy, s=55, color=color, label=label
            )
        else:
            bx.plot(
                points.coverage,
                points.risk,
                marker="o",
                lw=2.3,
                color=color,
                label=label,
            )
    ax.set_yticks(range(4), names)
    ax.set_ylim(3.6, -0.6)
    ax.set_title("Three-way verdict accuracy", loc="left", color=INK, weight="bold")
    bx.set_title("Error rate among answers", loc="left", color=INK, weight="bold")
    bx.set_ylim(0, 1)
    bx.set_xlabel("Coverage of all claims")
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    ax.axvline(1 / 3, color="#a3aab2", ls="--")
    ax.set_xlabel("Dashed line = always abstain")
    for a in [ax, bx]:
        a.set_xlim(0, 1.01)
        a.xaxis.set_major_formatter(PercentFormatter(1))
        a.spines[:].set_visible(False)
        a.tick_params(length=0, colors=INK)
        a.grid(axis="x", alpha=0.24)
        a.set_axisbelow(True)
    fig.savefig(out / "coverage.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    dev = pd.read_csv(out / "dev_summary.csv").set_index("system")
    order = ["closed", "irrelevant", "incomplete", "direct", "oracle"]
    old = pd.read_csv(out / "legacy_controls.csv").set_index("system")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(top=0.73, bottom=0.19, left=0.18, right=0.96, wspace=0.16)
    fig.text(
        0.035,
        0.91,
        "What changes when the evidence changes?",
        color=INK,
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.035,
        0.84,
        "18 development claims   /   Gold evidence omits verdict labels   /   Controls retain the original claim labels",
        fontsize=10,
        color=INK,
    )
    for j, (a, metric, title) in enumerate(
        zip(axes, ["accuracy", "coverage"], ["Verdict accuracy", "Answer coverage"])
    ):
        for offset, values, label, color in [
            (-0.16, old.loc[order, metric], "Original 3B", COLORS[0]),
            (0.16, dev.loc[["4b-" + x for x in order], metric], "Direct 4B", COLORS[2]),
        ]:
            a.barh(
                [i + offset for i in range(len(order))],
                values,
                height=0.29,
                color=color,
                label=label,
            )
        a.set_yticks(
            range(5),
            ["Closed book", "Irrelevant", "Incomplete", "Selected sentences", "Oracle"]
            if j == 0
            else [""] * 5,
        )
        a.invert_yaxis()
        a.set_title(title, loc="left", color=INK, weight="bold")
        a.set_xlim(0, 1)
        a.xaxis.set_major_formatter(PercentFormatter(1))
        a.spines[:].set_visible(False)
        a.tick_params(length=0, colors=INK)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.11), ncol=2, frameon=False)
    fig.savefig(out / "controls.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
