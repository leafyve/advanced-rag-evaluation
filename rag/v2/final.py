"""Lock the inference protocol before scoring. Runs refuse mixed or overwritten outputs."""

import argparse
from pathlib import Path
from hashlib import sha256
from .splits import read, write, ROOT
from .experiment import run, GRID
from .runtime import logs

LOCK = Path("configs/v2-final.json")


def fingerprint():
    paths = ["configs/experiment.json", "configs/v2.json", "configs/v2-split.json"]
    paths += [
        f"rag/v2/{name}.py"
        for name in ["compact", "prompts", "context", "experiment", "scoring"]
    ]
    return {
        p: sha256(Path(p).read_text(encoding="utf8").encode()).hexdigest()
        for p in paths
    }


def freeze(method):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    if list((ROOT / "final").glob("*-*.jsonl")):
        raise ValueError("Challengers already run")
    split = read("configs/v2-split.json")
    if [r["qid"] for r in logs(ROOT / "dev" / f"4b-{method}.jsonl")] != split["dev"]:
        raise ValueError("Incomplete prompt pilot")
    write(
        LOCK,
        dict(
            method=method,
            architecture=GRID[method],
            models=["3b", "4b", "7b"],
            baseline="legacy",
            primary="4b",
            endpoint="three_way_accuracy",
            secondary="correct_and_grounded",
            fingerprints=fingerprint(),
        ),
    )


def locked():
    spec = read(LOCK)
    if spec["fingerprints"] != fingerprint():
        raise ValueError("Protocol drift")
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--freeze", choices=["compact", "verbal", "direct", "extract", "few"]
    )
    parser.add_argument("--model", choices=["3b", "4b", "7b"])
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    if args.model:
        run("final", args.model, [locked()["method"]])
