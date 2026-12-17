"""Paired resampling of ratios with changing answer sets."""

import numpy as np
from rag.v2.scoring import SUBSTANTIVE


def indicators(rows):
    answered = np.array([r["pred"] in SUBSTANTIVE for r in rows])
    grounded = np.array([bool(r["grounded"]) for r in rows])
    correct = np.array([r["pred"] == r["gold"] for r in rows])
    nei = np.array([r["gold"] == "NEI" for r in rows])
    total = np.ones(len(rows), dtype=bool)
    return {
        "groundedness": (grounded, answered),
        "unsupported_rate": (answered & ~grounded, total),
        "false_assertions": (answered & nei, nei),
        "yield": (grounded, total),
        "coverage": (answered, total),
        "accuracy": (correct, total),
        "selective_accuracy": (correct & answered, answered),
        "incorrect_abstention": (
            np.array([r["pred"] == "NEI" for r in rows]) & ~nei,
            ~nei,
        ),
        "wrong_polarity": (answered & ~nei & ~correct, total),
        "unsupported_correct": (answered & correct & ~grounded, total),
        "all_refs_annotated": (
            np.array([r["all_refs_annotated"] for r in rows]),
            answered,
        ),
    }


def bootstrap(groups, cfg):
    base = groups[cfg["reference"]]
    ids = [(r["qid"], r["gold"]) for r in base]
    if not ids or len({i for i, _ in ids}) != len(ids):
        raise ValueError("Duplicate or empty sample")
    rng = np.random.default_rng(cfg["seed"])
    by_label = {}
    for j, (_, label) in enumerate(ids):
        by_label.setdefault(label, []).append(j)
    draws = np.hstack(
        [rng.choice(v, (cfg["resamples"], len(v))) for v in by_label.values()]
    )

    def estimates(pair):
        num, den = pair
        count = den[draws].sum(axis=1)
        values = np.divide(
            num[draws].sum(axis=1),
            count,
            out=np.full(len(draws), np.nan),
            where=count > 0,
        )
        return (num.sum() / den.sum() if den.any() else None), values

    def bounds(x):
        valid = x[np.isfinite(x)]
        return (
            np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else [None, None]
        )

    ref = {k: estimates(v) for k, v in indicators(base).items()}
    for name, rows in groups.items():
        if [(r["qid"], r["gold"]) for r in rows] != ids:
            raise ValueError("Claim alignment")
        for k, pair in indicators(rows).items():
            b, bs = ref[k]
            v, vs = estimates(pair)
            lo, hi = bounds(vs)
            dl, dh = bounds(vs - bs)
            yield dict(
                arm=name,
                metric=k,
                numerator=int(pair[0].sum()),
                denominator=int(pair[1].sum()),
                value=v,
                low=lo,
                high=hi,
                delta=v - b if b is not None and v is not None else None,
                delta_low=dl,
                delta_high=dh,
                paired_draws=int(np.isfinite(vs - bs).sum()),
            )
