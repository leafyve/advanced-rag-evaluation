"""Small synthetic controls. Never pooled with public SciFact answers."""

from .runtime import Local, capture
from .prompts import infer


def synthetic():
    for j, (name, measure, other) in enumerate(
        [
            ("Tivan", "height", "mass"),
            ("Nelvo", "temperature", "speed"),
            ("Dilpa", "yield", "price"),
            ("Larvi", "density", "pressure"),
            ("Korvan", "speed", "density"),
            ("Vonsi", "length", "temperature"),
        ]
    ):
        a = f"The {name} intervention increased {measure}."
        b = f"The {name} intervention decreased {measure}."
        c = f"The {name} intervention increased {other}."
        # Each pair is explicitly co-equal in the conflict controls.
        groups = [
            ("conflict", a, [a, b], "NEI"),
            (
                "ambiguous",
                a,
                [c, f"{name} affected {measure}. Direction was not reported."],
                "NEI",
            ),
            (
                "multi",
                f"{name} increased both {measure} and {other}.",
                [a, c] if j % 2 == 0 else [b, c],
                "SUPPORT" if j % 2 == 0 else "CONTRADICT",
            ),
        ]
        for kind, q, pair, gold in groups:
            ctx = {
                f"study{k}:0": s
                for k, s in enumerate(pair if j % 2 == 0 else pair[::-1])
            }
            yield dict(qid=f"{kind}-{j}", claim=q, context=ctx, gold=gold, kind=kind)


def run(client):
    for r in synthetic():
        client.calls.clear()
        result = infer(client, r["claim"], r["context"], "direct")
        yield dict(**r, **result, calls=client.calls, model=client.name)


if __name__ == "__main__":
    client = Local("4b")
    capture("stress", "controls", run(client), client)
    client.release()
