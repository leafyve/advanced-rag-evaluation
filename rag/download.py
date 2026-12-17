"""Download only the model files needed for offline inference."""

import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from time import sleep

CACHE = Path(".cache")
CONFIG = json.loads(Path("configs/experiment.json").read_text())


def fetch(url, path, sha=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(url, timeout=120) as response:
                    content = response.read()
                if not content or (sha and hashlib.sha256(content).hexdigest() != sha):
                    raise ValueError(f"Checksum mismatch {path}")
                temp = path.with_suffix(path.suffix + ".part")
                temp.write_bytes(content)
                temp.replace(path)
                break
            except OSError:
                if attempt == 3:
                    raise
                sleep(2**attempt)
    if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Corrupt cache file {path}")
    return path


def weights(key):
    repo, rev = CONFIG["models"][key]
    directory = CACHE / rev
    meta = fetch(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
        directory / "manifest.json",
    )
    entries = json.loads(meta.read_bytes())
    if entries["sha"] != rev:
        raise ValueError("Wrong revision")
    for item in entries["siblings"]:
        name = item["rfilename"]
        if name in {
            "config.json",
            "modules.json",
            "1_Pooling/config.json",
            "sentence_bert_config.json",
            "config_sentence_transformers.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "model.safetensors",
        }:
            fetch(
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                directory / name,
                item.get("lfs", {}).get("sha256"),
            )
    print("Ready", repo, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(weights, CONFIG["models"]))
