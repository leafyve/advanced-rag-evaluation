"""Evidence-only postprocessing. Decisions never receive reference annotations."""

from itertools import combinations
from rag.v2.context import terms
from rag.v2.prompts import validate

ARMS = ("baseline", "pair", "gate", "corroborated", "verified")
OPPOSITE = {"SUPPORT": "CONTRADICT", "CONTRADICT": "SUPPORT"}


def overlap(a, b):
    left, right = terms(a), terms(b)
    return len(left & right) / max(1, len(left | right))


# A counter-result must address the same subject and outcome. Preserve numbers.
DIRECTION = set(
    "increase increased raise raised decrease decreased lower lowered reduce reduced improve improved fell rose did not no effect unchanged change higher lower than result observed found showed".split()
)


def aligned(q, s):
    anchors = terms(q) - DIRECTION
    return bool(anchors) and len(anchors & terms(s)) / len(anchors) >= 0.8


def conflict(q, ctx, single, cut):
    # Require opposing, closely matched readings. A different endpoint is not a rebuttal.
    for a, b in combinations(sorted(single), 2):
        if a.partition(":")[0] == b.partition(":")[0]:
            continue
        if not all(aligned(q, ctx[k]) for k in (a, b)):
            continue
        if (
            overlap(ctx[a], ctx[b]) < 0.45
            or min(overlap(q, ctx[k]) for k in (a, b)) < 0.28
        ):
            continue
        for v, other in OPPOSITE.items():
            if single[a][v] >= cut and single[b][other] >= cut:
                return [a, b]
    return []


def apply(q, ctx, base, scores, arm, cfg):
    if arm not in ARMS:
        raise ValueError(arm)
    v = base["verdict"]
    if v not in OPPOSITE or arm == "baseline":
        return base
    ref = base["references"][0]
    single, pairs = scores["single"], scores["pairs"]
    if set(single) != set(ctx) or ref not in ctx:
        raise ValueError("Evidence mismatch")

    def decline(status, keys):
        return {
            **validate({"v": "N", "p": 0, "e": []}, ctx),
            "status": status,
            "flagged": keys,
        }

    if arm == "verified":
        opposing = conflict(q, ctx, single, cfg["opposition"])
        if opposing:
            return decline("conflict", opposing)
    # Add at most one corroborating sentence from the same study.
    other = OPPOSITE[v]
    candidates = []
    for k, p in pairs.items():
        if k == ref or k.split(":")[0] != ref.split(":")[0]:
            raise ValueError("Unexpected pair")
        if single[k][other] > 0.8 or p[other] > 0.8:
            continue
        strength = max(single[k][v], p[v])
        if strength < cfg["pair_min"]:
            continue
        relevance = overlap(q, ctx[k])
        gain = p[v] - single[ref][v]
        if single[k][v] < cfg["pair_min"] and gain < 0.15:
            continue
        candidates.append((0.45 * single[k][v] + 0.35 * p[v] + 0.2 * relevance, k))
    refs = [ref]
    strength = single[ref][v]
    if candidates and arm != "gate":
        k = max(candidates)[1]
        refs.append(k)
        strength = max(strength, pairs[k][v], single[k][v])
    if arm != "pair" and strength < cfg["min_score"]:
        return decline("unverified", refs)
    result = validate(
        {
            "v": v,
            "p": round(base["confidence"] * 100),
            "e": [list(ctx).index(k) + 1 for k in refs],
        },
        ctx,
    )
    return {**result, "status": "paired" if len(refs) == 2 else "answered"}
