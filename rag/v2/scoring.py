"""Paired claim-level scoring. INVALID is a fourth prediction, never a gold class."""

from collections import Counter
import numpy as np
from .context import covers
from .splits import LABELS, SEED

SUBSTANTIVE = {"SUPPORT", "CONTRADICT"}


def error(row):
    y, g = row["pred"], row["gold"]
    if y == "INVALID":
        return "citation_invalid" if row["status"] == "citation" else "schema"
    if g == "NEI":
        return "correct_abstention" if y == "NEI" else "false_assertion"
    if row["mode"] == "closed":
        return "closed_correct" if y == g else "closed_error"
    if row.get("grounded"):
        return "grounded"
    if not row["has_paper"]:
        return "retrieval"
    if not row["complete_context"]:
        return "selection"
    if y == "NEI":
        return "false_abstention"
    if y != g:
        return "wrong_polarity"
    return "citation_miss"


def score(row, data, mode):
    ref = data.claims[row["qid"]]
    ctx = row["context"]
    gold = ref["label"]
    legacy = row["system"] == "legacy"
    if legacy:
        refs = [row["source"]] if row["source"] else []
        pred = (
            row["label"]
            if row["status"] in {"answered", "no_context", "model_abstained"}
            else "INVALID"
        )
    else:
        refs = row["references"]
        pred = row["verdict"]
    doc_ids = {key.split(":")[0] for key in ctx}
    cited = {key: ctx[key] for key in refs if key in ctx}
    applicable = mode != "closed" and (
        pred in SUBSTANTIVE or row["status"] == "citation"
    )
    valid = bool(refs) and len(cited) == len(refs)
    correct = (
        valid
        and pred == gold
        and all(key.split(":")[0] in ref["evidence"] for key in refs)
    )
    grounded = correct and covers(cited, ref, data.sentences)
    calls = row["calls"]
    result = dict(
        qid=row["qid"],
        gold=gold,
        pred=pred,
        mode=mode,
        status=row["status"],
        confidence=row.get("confidence"),
        references=refs,
        context=list(ctx),
        has_paper=bool(doc_ids & ref["evidence"].keys()),
        complete_context=covers(ctx, ref, data.sentences),
        citation_valid=valid if applicable else None,
        citation_correct=correct if applicable else None,
        grounded=grounded if mode != "closed" else None,
        input_tokens=sum(c["input"] for c in calls),
        output_tokens=sum(c["output"] for c in calls),
        ms=sum(c["ms"] for c in calls),
        decode_s=sum(c["decode_s"] for c in calls),
        multi=len(ref["evidence"]) > 1,
    )
    result["category"] = error(result)
    return result


def mean(values):
    nums = [float(v) for v in values if v is not None]
    return sum(nums) / len(nums) if nums else None


def metrics(rows):
    matrix = {g: dict.fromkeys([*LABELS, "INVALID"], 0) for g in LABELS}
    for r in rows:
        matrix[r["gold"]][r["pred"]] += 1
    per = {}
    for g in LABELS:
        tp = matrix[g][g]
        actual = sum(matrix[g].values())
        predicted = sum(t[g] for t in matrix.values())
        per[g] = dict(
            precision=tp / predicted if predicted else 0,
            recall=tp / actual if actual else 0,
            f1=2 * tp / (actual + predicted) if actual + predicted else 0,
            support=actual,
        )
    answered = [r for r in rows if r["pred"] in SUBSTANTIVE]
    positives = [r for r in rows if r["gold"] in SUBSTANTIVE]
    correct = [r["pred"] == r["gold"] for r in rows]
    seconds = sum(r.get("decode_s", 0) for r in rows)
    latency = [r.get("ms") for r in rows if r.get("ms") is not None]
    n = len(rows)
    low, high = interval(rows, correct)
    return dict(
        n=n,
        accuracy=mean(correct),
        low=low,
        high=high,
        macro_f1=mean(c["f1"] for c in per.values()),
        valid=mean(r["pred"] != "INVALID" for r in rows),
        coverage=len(answered) / n,
        selective_accuracy=mean(r["pred"] == r["gold"] for r in answered),
        correct_abstention=mean(r["pred"] == "NEI" for r in rows if r["gold"] == "NEI"),
        false_abstention=mean(r["pred"] == "NEI" for r in positives),
        citation_valid=mean(r["citation_valid"] for r in rows),
        citation_correct=mean(r["citation_correct"] for r in rows),
        citation_complete=mean(r["grounded"] for r in positives),
        groundedness=mean(r["grounded"] for r in answered),
        correct_and_grounded=mean(r["grounded"] for r in rows),
        mean_ms=mean(latency),
        p95_ms=float(np.percentile(latency, 95)) if latency else None,
        tokens_s=sum(r["output_tokens"] for r in rows) / seconds if seconds else None,
        mean_tokens=mean(
            r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows
        )
        if seconds
        else None,
        per_class=per,
        confusion=matrix,
    )


def interval(rows, values):
    """Stratified paired percentile bootstrap, preserving the observed label mix."""
    rng = np.random.default_rng(SEED)
    totals = np.zeros(5000)
    for label in LABELS:
        x = [float(v) for r, v in zip(rows, values, strict=True) if r["gold"] == label]
        if x:
            totals += rng.choice(x, (len(totals), len(x))).sum(axis=1)
    return np.percentile(totals / len(rows), [2.5, 97.5]).tolist()


def comparison(rows, reference, metric="accuracy"):
    if len(rows) != len(reference) or len(set(r["qid"] for r in rows)) != len(rows):
        raise ValueError("Unpaired records")

    def value(r):
        if metric == "grounded":
            return int(r["grounded"])
        return int(r["gold"] == r["pred"])

    delta = []
    for r, base in zip(rows, reference):
        if (r["qid"], r["gold"]) != (base["qid"], base["gold"]):
            raise ValueError("Mismatched pairing")
        delta.append(value(r) - value(base))
    low, high = interval(rows, delta)
    return dict(
        metric=metric,
        delta=mean(delta),
        low=low,
        high=high,
        wins=delta.count(1),
        losses=delta.count(-1),
        ties=delta.count(0),
    )


def risk(rows):
    answered = [
        r for r in rows if r["pred"] in SUBSTANTIVE and r["confidence"] is not None
    ]
    points = []
    for threshold in sorted({r["confidence"] for r in answered}, reverse=True):
        keep = [r for r in answered if r["confidence"] >= threshold]
        points.append(
            dict(
                threshold=threshold,
                coverage=len(keep) / len(rows),
                risk=mean(r["pred"] != r["gold"] for r in keep),
            )
        )
    return points


def categories(rows):
    return dict(Counter(r["category"] for r in rows))
