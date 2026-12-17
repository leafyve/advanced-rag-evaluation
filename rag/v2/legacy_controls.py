"""Original model and prompt on development controls. Diagnostic only."""

from rag.data import load
from rag.generation import answer
from .context import Windows
from .experiment import inputs
from .runtime import Local, capture


def legacy_context(ctx):
    by_doc = {}
    for key, text in ctx.items():
        by_doc.setdefault(key.split(":")[0], []).append(text)
    return {k: "\n".join(v) for k, v in by_doc.items()}


def rows(client, selector, mode):
    for i, q, ctx in inputs(selector, "dev", mode):
        client.calls.clear()
        context = legacy_context(ctx)
        result = answer(client, q, context, mode == "closed")
        yield dict(
            qid=i,
            model="3b",
            system="legacy",
            context=context,
            calls=client.calls,
            **result,
        )


if __name__ == "__main__":
    client = Local("3b")
    selector = Windows(load())
    try:
        for mode in ["oracle", "incomplete", "irrelevant", "closed", "direct"]:
            capture(mode, "legacy_controls", rows(client, selector, mode), client)
    finally:
        client.release()
