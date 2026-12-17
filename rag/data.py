"""Verify archives and join BEIR rankings to original sentence-level annotations."""

import csv
import io
import json
import re
import tarfile
import zipfile
from dataclasses import dataclass
from .download import CACHE, fetch

SOURCES = {
    "scifact.zip": (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    ),
    "data.tar.gz": (
        "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
        "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be",
    ),
}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    metadata: dict


@dataclass
class Dataset:
    docs: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, dict[str, int]]]
    claims: dict
    sentences: dict


def unique(rows, key):
    result = {}
    for row in rows:
        i = str(row[key])
        if not i.strip() or i in result:
            raise ValueError(f"Invalid or duplicate ID {i}")
        result[i] = row
    return result


def dev_ids(queries, train, test):
    def norm(i):
        return " ".join(re.findall(r"\w+", queries[i].casefold()))

    heldout = set(map(norm, test))
    return sorted(i for i in train if norm(i) not in heldout)


def load():
    paths = [fetch(url, CACHE / name, sha) for name, (url, sha) in SOURCES.items()]
    with zipfile.ZipFile(paths[0]) as z, tarfile.open(paths[1]) as t:

        def read(name):
            return unique(map(json.loads, z.open("scifact/" + name + ".jsonl")), "_id")

        def original(name, key):
            return unique(
                map(json.loads, t.extractfile("data/" + name + ".jsonl")), key
            )

        raw = read("corpus")
        docs = [
            Document(i, d["title"], d["text"], d["metadata"]) for i, d in raw.items()
        ]
        queries = {i: q["text"] for i, q in read("queries").items()}
        sentences = {i: d["abstract"] for i, d in original("corpus", "doc_id").items()}
        if (
            len(docs) != 5183
            or raw.keys() != sentences.keys()
            or any(not d.text.strip() for d in docs)
        ):
            raise ValueError("Corrupt corpus")
        qrels, claims = {}, {}
        for split, name, expected in [("dev", "train", 809), ("test", "test", 300)]:
            rel = {}
            with z.open(f"scifact/qrels/{name}.tsv") as f:
                for q, d, s in list(
                    csv.reader(io.TextIOWrapper(f, encoding="utf8"), delimiter="\t")
                )[1:]:
                    if (
                        q not in queries
                        or d not in raw
                        or int(s) <= 0
                        or d in rel.setdefault(q, {})
                    ):
                        raise ValueError("Invalid qrel")
                    rel[q][d] = int(s)
            refs = original("claims_" + ("train" if split == "dev" else "dev"), "id")
            if (
                len(rel) != expected
                or rel.keys() != refs.keys()
                or claims.keys() & refs.keys()
            ):
                raise ValueError("Split mismatch")
            for i, c in refs.items():
                if queries[i] != c["claim"] or not queries[i].strip():
                    raise ValueError("Query mismatch")
                labels = set()
                for d, groups in c["evidence"].items():
                    for g in groups:
                        labels.add(g["label"])
                        if not all(0 <= j < len(sentences[d]) for j in g["sentences"]):
                            raise ValueError("Invalid rationale")
                if len(labels) > 1 or labels - {"SUPPORT", "CONTRADICT"}:
                    raise ValueError("Ambiguous label")
                c["label"] = next(iter(labels), "NEI")
            qrels[split] = rel
            claims.update(refs)
    return Dataset(docs, queries, qrels, claims, sentences)


if __name__ == "__main__":
    data = load()
    print(
        len(data.docs),
        len(dev_ids(data.queries, data.qrels["dev"], data.qrels["test"])),
        len(data.qrels["test"]),
    )
