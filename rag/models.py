import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .download import CACHE, CONFIG


class Encoder:
    def __init__(self, name):
        import torch
        from sentence_transformers import SentenceTransformer

        rev = CONFIG["models"][name][1]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(
            str((CACHE / rev).resolve()), device=self.device, local_files_only=True
        )
        self.key = f"{rev}/{self.model.max_seq_length}/{self.device}/{CONFIG['batch']}"
        self.parameters = sum(p.numel() for p in self.model.parameters())

    def encode(self, texts):
        return self.model.encode(
            texts,
            batch_size=CONFIG["batch"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")


class CrossEncoder:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        path = CACHE / CONFIG["models"]["cross"][1]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True
        ).eval()
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, query, texts):
        import torch

        scores = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                batch = texts[i : i + 32]
                inputs = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.model.device)
                scores.extend(self.model(**inputs).logits.flatten().cpu().tolist())
        return scores


def cached(encoder, texts, cache: Path = CACHE):
    key = hashlib.sha256(
        json.dumps([encoder.key, texts], ensure_ascii=False).encode()
    ).hexdigest()
    path = cache / (key + ".npy")
    hit = path.is_file()
    vectors = np.load(path, allow_pickle=False) if hit else encoder.encode(texts)
    if (
        vectors.ndim != 2
        or len(vectors) != len(texts)
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Invalid embedding matrix")
    if not hit:
        cache.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(f".{os.getpid()}.npy")
        np.save(tmp, vectors, allow_pickle=False)
        tmp.replace(path)
    return vectors, hit
