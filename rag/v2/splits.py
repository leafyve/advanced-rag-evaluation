import json
import random
import re
from pathlib import Path
from rag.data import load, dev_ids

LABELS = ["SUPPORT", "CONTRADICT", "NEI"]
ROOT = Path(".cache/v2")
ROOT.mkdir(parents=True, exist_ok=True)
SEED = 2718


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def split_ids(data):
    rng = random.Random(SEED)
    old_dev = read("reports/dev_manifest.json")["ids"]
    used = set(old_dev + read("reports/test_manifest.json")["ids"])
    used.add(dev_ids(data.queries, data.qrels["dev"], data.qrels["test"])[0])

    def papers(i):
        return (
            set(data.claims[i]["cited_doc_ids"])
            | set(map(int, data.claims[i]["evidence"]))
            | set(map(int, data.qrels["dev"].get(i, data.qrels["test"].get(i, {}))))
        )

    def norm(i):
        return " ".join(re.findall(r"\w+", data.queries[i].casefold()))

    excluded = set.union(*(papers(i) for i in used))
    seen = set(map(norm, used))
    pool = []
    for i in sorted(data.qrels["dev"]):
        if i not in used and norm(i) not in seen and not papers(i) & excluded:
            pool.append(i)
            seen.add(norm(i))

    def balanced(source, n):
        sample = []
        for label in LABELS:
            choices = [i for i in source if data.claims[i]["label"] == label]
            sample += rng.sample(choices, n)
        rng.shuffle(sample)
        return sample

    return {
        "dev": balanced(old_dev, 6),
        "final": balanced(pool, 40),
        "seed": SEED,
        "eligible": len(pool),
    }


if __name__ == "__main__":
    frozen = split_ids(load())
    write("configs/v2-split.json", frozen)
    print(frozen["eligible"], len(frozen["dev"]), len(frozen["final"]))
