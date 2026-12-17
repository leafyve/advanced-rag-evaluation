"""Document-level scores. Multiple chunks of one paper count once."""

from math import log2


def retrieval(ranked, grades, k):
    if k < 1:
        raise ValueError("k must be positive")
    gains = [grades.get(i, 0) for i in list(dict.fromkeys(ranked))[:k]]
    positives = [v for v in grades.values() if v > 0]
    hits = [i for i, v in enumerate(gains, 1) if v > 0]

    def dcg(values):
        return sum((2**v - 1) / log2(i + 1) for i, v in enumerate(values, 1))

    ideal = dcg(sorted(positives, reverse=True)[:k])
    return dict(
        recall=len(hits) / max(1, len(positives)),
        precision=len(hits) / k,
        rr=1 / hits[0] if hits else 0,
        ndcg=dcg(gains) / ideal if ideal else 0,
    )
