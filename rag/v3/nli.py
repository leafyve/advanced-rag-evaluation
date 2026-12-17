"""Independent per-sentence NLI scores. No gold labels enter this module."""

from pathlib import Path
from rag.download import fetch
from rag.v2.splits import read

REPO = "cross-encoder/nli-deberta-v3-small"
REV = "fa2804872c3b4bd748f38c0185cc85775361e735"
DIRECTORY = Path(".cache/v3") / REV


def download():
    manifest = read(
        fetch(
            f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",
            DIRECTORY / "manifest.json",
        )
    )
    if manifest["sha"] != REV:
        raise ValueError("NLI revision mismatch")
    for item in manifest["siblings"]:
        name = item["rfilename"]
        if name in {
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "added_tokens.json",
        }:
            fetch(
                f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
                DIRECTORY / name,
                item.get("lfs", {}).get("sha256"),
            )
            print("Verified", name, flush=True)


class Examiner:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = (
            AutoModelForSequenceClassification.from_pretrained(
                DIRECTORY, local_files_only=True
            )
            .eval()
            .to(self.device)
        )
        self.tok = AutoTokenizer.from_pretrained(DIRECTORY, local_files_only=True)
        if self.net.config.id2label != {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }:
            raise ValueError("Unexpected NLI labels")

    def assess(self, claim, context):
        import torch

        if not context:
            return {}
        with torch.inference_mode():
            batch = self.tok(
                list(context.values()),
                [claim] * len(context),
                padding=True,
                return_tensors="pt",
            )
            if batch.input_ids.shape[1] > 512:
                raise ValueError("Evidence pair exceeds NLI capacity")
            probs = self.net(**batch.to(self.device)).logits.softmax(-1).tolist()
        return {
            k: dict(zip(("CONTRADICT", "SUPPORT", "NEI"), p, strict=True))
            for k, p in zip(context, probs, strict=True)
        }


if __name__ == "__main__":
    download()
