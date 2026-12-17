"""Paired resampling by query. No assumption that rankings are independent."""

import numpy as np
import pandas as pd


def paired(frame, metric, reference, seed, repeats=5000):
    wide = frame.pivot(index="qid", columns="system", values=metric)
    if wide.isna().any().any() or not len(wide):
        raise ValueError("Unpaired cases or missing metric")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(wide), size=(repeats, len(wide)))
    rows = []
    for system in wide:
        if system == reference:
            continue
        diff = (wide[system] - wide[reference]).to_numpy()
        low, high = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
        rows.append(
            dict(
                metric=metric,
                system=system,
                reference=reference,
                delta=diff.mean(),
                low=low,
                high=high,
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                ties=int((diff == 0).sum()),
            )
        )
    return pd.DataFrame(rows)
