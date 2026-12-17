"""Score individual citations and bounded pairs from the same study."""


def candidates(ctx, ref):
    doc, pos = ref.split(":")
    for k, text in ctx.items():
        if k == ref or k.split(":")[0] != doc:
            continue
        a, b = sorted([k, ref], key=lambda x: int(x.split(":")[1]))
        if len(ctx[a].split()) + len(ctx[b].split()) <= 120:
            yield k, ctx[a] + " " + ctx[b]


def assess(examiner, q, ctx, answer):
    if answer["verdict"] not in {"SUPPORT", "CONTRADICT"}:
        return {"single": {}, "pairs": {}}
    ref = answer["references"][0]
    both = dict(candidates(ctx, ref))
    return {"single": examiner.assess(q, ctx), "pairs": examiner.assess(q, both)}
