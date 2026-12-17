"""Select whole source sentences. The oracle is isolated from operational retrieval."""

import re
import math
from collections import Counter
from rag.generation import UNTRUSTED
from rag.search import tokens
from .splits import read

STOP = set(
    "a an the for of in is by have has and on that are or to from as it at with was be were".split()
)


def terms(s):
    return {w.removesuffix("s") for w in tokens(s) if w not in STOP}


def budget(ordered, limit, words):
    chosen = {}
    for key, text in ordered:
        if len(chosen) >= limit:
            break
        if key in chosen or UNTRUSTED.search(text) or not text.strip():
            continue
        length = len(text.split())
        if length <= words:
            chosen[key] = text
            words -= length
    return chosen


class Windows:
    def __init__(self, data):
        self.data = data
        self.cfg = read("configs/v2.json")
        counts = Counter(w for d in data.docs for w in terms(d.text))
        self.idf = {w: math.log(1 + len(data.docs) / v) for w, v in counts.items()}

    def rank(self, q, docs):
        query = terms(q)
        scored = []
        for rank, d in enumerate(docs):
            sentences = self.data.sentences[d]
            raw = [
                sum(self.idf.get(w, 1) for w in terms(s) & query)
                / math.sqrt(15 + len(s.split()))
                for s in sentences
            ]
            for j, text in enumerate(sentences):
                neighbor = max(raw[max(0, j - 1) : j + 2])
                score = (raw[j] + 0.32 * neighbor + 0.3 * (j == len(sentences) - 1)) / (
                    1 + 0.45 * rank
                )
                scored.append((score, f"{d}:{j}", text))
        return [(k, s) for _, k, s in sorted(scored, key=lambda r: -r[0])]

    def select(self, q, chunks, mode):
        if mode == "closed":
            return {}
        if mode == "chunk":
            return budget(
                [(f"{c['doc']}:w{c['start']}-{c['end']}", c["text"]) for c in chunks],
                3,
                460,
            )
        ranked = self.rank(q, [c["doc"] for c in chunks])
        return budget(
            ranked,
            3 if mode == "short" else self.cfg["max_sentences"],
            self.cfg["word_budget"],
        )

    def diagnostic(self, i, mode):
        data = self.data
        ref = data.claims[i]
        gold = {
            f"{d}:{j}"
            for d, groups in ref["evidence"].items()
            for g in groups
            for j in g["sentences"]
        }
        docs = sorted(set(map(str, ref["cited_doc_ids"])) | set(ref["evidence"]))
        if mode == "irrelevant":
            # A deterministic negative with no shared content term and no annotated paper.
            query = terms(data.queries[i])
            docs = [
                d.id
                for d in data.docs
                if d.id not in docs and not terms(d.title + " " + d.text) & query
            ][:1]
        ranked = self.rank(data.queries[i], docs)
        if mode == "oracle":
            ranked.sort(key=lambda x: x[0] not in gold)
        elif mode == "incomplete":
            ranked = [r for r in ranked if r[0] not in gold]
        elif mode != "irrelevant":
            raise ValueError(mode)
        return budget(ranked, self.cfg["max_sentences"], self.cfg["word_budget"])


def covers(evidence, ref, sentences):
    def norm(s):
        return " ".join(s.casefold().split())

    for doc, groups in ref["evidence"].items():
        texts = [norm(text) for k, text in evidence.items() if k.split(":")[0] == doc]
        for g in groups:
            if g["sentences"] and all(
                any(norm(sentences[doc][j]) in text for text in texts)
                for j in g["sentences"]
            ):
                return True
    return False


def clauses(q):
    parts = [
        s.strip()
        for s in re.split(r"\s+(?:and|but|whereas|while)\s+|;\s+", q, flags=re.I)
        if s.strip()
    ]
    return parts[:3] if len(parts) <= 3 else [*parts[:2], " ".join(parts[2:])]
