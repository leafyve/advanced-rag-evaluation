"""Held-out synthetic controls. Fictional measurements, two source orders each."""


def controls():
    for j, (device, measure, another) in enumerate(
        [
            ("Rilo", "torque", "speed"),
            ("Quaro", "voltage", "current"),
            ("Eldin", "pressure", "volume"),
            ("Zumex", "brightness", "contrast"),
            ("Xalvo", "amplitude", "frequency"),
            ("Berol", "strength", "weight"),
        ]
    ):
        statement = f"{device} increased {measure} in steel samples."
        opposite = f"{device} decreased {measure} in steel samples."
        for kind, a, b, gold in [
            ("opposition", statement, opposite, "NEI"),
            (
                "paraphrase",
                f"In steel samples {device} raised {measure}.",
                f"{device} lowered {measure} in steel samples.",
                "NEI",
            ),
            ("population", statement, opposite.replace("steel", "copper"), "SUPPORT"),
            ("outcome", opposite, statement.replace(measure, another), "CONTRADICT"),
            (
                "consensus",
                statement,
                f"In steel samples {device} raised {measure}.",
                "SUPPORT",
            ),
            (
                "ambiguous",
                f"{device} changed {measure} in steel samples. Direction was unspecified.",
                f"{device} increased {another} in steel samples.",
                "NEI",
            ),
        ]:
            for order in [0, 1]:
                items = [("paperA:0", a), ("paperB:0", b)]
                yield dict(
                    qid=f"{kind}-{j}-{order}",
                    kind=kind,
                    order=order,
                    claim=statement,
                    context=dict(items[::-1] if order else items),
                    gold=gold,
                )
