"""Benchmark per-query online inference separately from offline indexing."""

import argparse
import json
import random
import platform
import hashlib
from pathlib import Path
from time import perf_counter
import torch
import faiss
import pandas as pd
import numpy as np
from .download import CONFIG as cfg
from .data import load, dev_ids, SOURCES
from .models import Encoder, CrossEncoder, cached
from .chunks import split
from .search import Search
from .metrics import retrieval


def setup():
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])


def save(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path.with_suffix(".csv"), index=False)
    df.to_json(path.with_suffix(".json"), orient="records", indent=2)


def manifest(out, name, **extra):
    out.mkdir(exist_ok=True, parents=True)
    doc = dict(
        config=cfg,
        archives=SOURCES,
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        config_sha256=hashlib.sha256(
            Path("configs/experiment.json").read_bytes()
        ).hexdigest(),
        **extra,
    )
    (out / f"{name}_manifest.json").write_text(json.dumps(doc, indent=2))


def run(stage, out):
    setup()
    data = load()
    dev = dev_ids(data.queries, data.qrels["dev"], data.qrels["test"])
    ids = (
        random.sample(dev, cfg["dev_n"])
        if stage == "dev"
        else sorted(data.qrels["test"])
    )
    manifest(out, stage, ids=ids)
    start = perf_counter()
    cross = CrossEncoder()
    cross_load = perf_counter() - start
    profiles = []
    rows = []
    for name, chunker in [
        ("l6", "sentence"),
        ("l3", "sentence"),
        ("l6", "fixed"),
        ("l6", "recursive"),
        ("l6", "semantic"),
    ]:
        start = perf_counter()
        encoder = Encoder(name)
        load_s = perf_counter() - start
        start = perf_counter()
        chunks = split(
            data.docs,
            chunker,
            **cfg["chunk"],
            encode=lambda texts, model=encoder: cached(model, texts)[0],
        )
        chunk_s = perf_counter() - start
        engine = Search(chunks, encoder, cross)
        t = perf_counter()
        _, hit = cached(encoder, [c.text for c in chunks])
        if not hit:
            raise RuntimeError("Expected cached embeddings")
        warm = perf_counter() - t
        methods = (
            cfg["architectures"] if (name, chunker) == ("l6", "sentence") else ["dense"]
        )
        profile = dict(
            model=name,
            chunker=chunker,
            load_s=load_s,
            cross_load_s=cross_load,
            max_tokens=encoder.model.max_seq_length,
            parameters=encoder.parameters,
            chunk_s=chunk_s,
            warm_read_s=warm,
            **engine.profile,
        )
        print(profile, flush=True)
        profiles.append(profile)
        for method in methods:
            label = f"{name}-{chunker}-{method}"
            t = perf_counter()
            engine.retrieve(data.queries[dev[0]], method, cfg["k"])
            first = (perf_counter() - t) * 1000
            for i in ids:
                t = perf_counter()
                hits = engine.retrieve(data.queries[i], method, cfg["k"])
                ms = (perf_counter() - t) * 1000
                docs = [c.doc for c in hits]
                row = dict(
                    system=label,
                    qid=i,
                    ms=ms,
                    warmup_ms=first,
                    ranking=" ".join(c.id for c in hits),
                )
                for k in sorted({1, 5, cfg["k"]}):
                    if k <= cfg["k"]:
                        row.update(
                            {
                                f"{key}@{k}": v
                                for key, v in retrieval(
                                    docs, data.qrels[stage][i], k
                                ).items()
                            }
                        )
                rows.append(row)
            print(stage, label, len(ids), flush=True)
        del engine, encoder
    save(profiles, out / (stage + "_profiles"))
    save(rows, out / (stage + "_cases"))
    frame = pd.DataFrame(rows)
    summary = frame.groupby("system", sort=False).mean(numeric_only=True)
    summary["p95_ms"] = frame.groupby("system").ms.quantile(0.95)
    save(summary.reset_index().to_dict("records"), out / (stage + "_summary"))
    print(summary.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run(args.stage, args.out)
