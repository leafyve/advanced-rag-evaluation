"""Lexical and dense passage retrieval with paper-level reciprocal rank fusion."""

import re
import math
from collections import defaultdict, Counter
from time import perf_counter
import numpy as np
import faiss
from .models import cached
from .download import CACHE, CONFIG


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def fusion(rankings, c):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            scores[item] += 1 / (c + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def variants(query, method):
    stop = set(
        "a an the is are was were in of for to by with on this that has have had from".split()
    )
    rewrite = " ".join(w for w in tokens(query) if w not in stop) or query
    parts = [
        p.strip()
        for p in re.split(
            r"\s+(?:and|but|whereas|while|which|because)\s+|[;,]\s+", query, flags=re.I
        )
        if len(tokens(p)) >= 2
    ][:3]
    if len(parts) < 2:
        words = query.split()
        mid = len(words) // 2
        parts = (
            [" ".join(words[: mid + 1]), " ".join(words[max(0, mid - 1) :])]
            if len(words) >= 8
            else [query]
        )
    choices = {
        "rewrite": [rewrite],
        "decompose": parts,
        "multi": [query, rewrite],
        "advanced": [query, rewrite, *parts],
    }
    return list(dict.fromkeys(choices.get(method, [query])))


class BM25:
    """Precompute Okapi weights in an inverted index, with positive Robertson IDF."""

    def __init__(self, texts, k1=1.5, b=0.75):
        counts = [Counter(tokens(s)) for s in texts]
        self.n = len(counts)
        mean = sum(map(Counter.total, counts)) / max(1, self.n) or 1
        postings = defaultdict(list)
        for i, row in enumerate(counts):
            norm = k1 * (1 - b + b * row.total() / mean)
            for word, tf in row.items():
                postings[word].append((i, tf * (1 + k1) / (tf + norm)))
        self.index = {}
        for term, entries in postings.items():
            ids, weights = zip(*entries)
            idf = math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            self.index[term] = (np.asarray(ids), np.asarray(weights) * idf)

    def rank(self, query):
        scores = np.zeros(self.n)
        for term in dict.fromkeys(tokens(query)):
            if term in self.index:
                inds, weights = self.index[term]
                scores[inds] += weights
        ids = np.flatnonzero(scores)
        return ids[np.argsort(-scores[ids], kind="stable")]


class Search:
    def __init__(self, chunks, encoder, cross=None, cache=CACHE):
        self.chunks, self.encoder, self.cross = chunks, encoder, cross
        texts = [c.text for c in chunks]
        start = perf_counter()
        self.bm = BM25(texts)
        sparse = perf_counter()
        vectors, hit = cached(encoder, texts, cache)
        middle = perf_counter()
        if CONFIG["index"] != "IndexFlatIP":
            raise ValueError("Unsupported index")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.profile = dict(
            cache_hit=hit,
            bm25_s=sparse - start,
            embedding_s=middle - sparse,
            index_s=perf_counter() - middle,
            chunks=len(chunks),
            dimension=vectors.shape[1],
            vector_mib=vectors.nbytes / 2**20,
        )

    def retrieve(self, query, method, k, metadata=None):
        if method not in CONFIG["architectures"] or k <= 0:
            raise ValueError("Invalid retrieval request")
        if not query.strip():
            return []
        depth = max(CONFIG["pool"], k)

        def papers(indices):
            found = {}
            for i in indices:
                chunk = self.chunks[i]
                if metadata and any(
                    chunk.metadata.get(key) != value for key, value in metadata.items()
                ):
                    continue
                found.setdefault(chunk.doc, chunk)
                if len(found) == depth:
                    break
            return found

        rankings = []
        queries = variants(query, method)
        if method != "bm25":
            vectors = self.encoder.encode(queries)
        for j, q in enumerate(queries):
            if method != "dense":
                rankings.append(papers(self.bm.rank(q)))
            if method != "bm25":
                n = min(len(self.chunks), depth * 4)
                while True:
                    _, idx = self.index.search(vectors[j : j + 1], n)
                    dense = papers(idx[0])
                    if len(dense) >= depth or n == len(self.chunks):
                        break
                    n = min(n * 2, len(self.chunks))
                rankings.append(dense)
        # Keep the earliest channel's passage for a paper (original BM25 first).
        lookup = {
            doc: chunk
            for ranking in reversed(rankings)
            for doc, chunk in ranking.items()
        }
        ids = fusion(rankings, CONFIG["rrf"])[:depth]
        if method in ("rerank", "advanced") and ids:
            if self.cross is None:
                raise ValueError("Cross encoder required")
            scores = self.cross(query, [lookup[d].text for d in ids])
            ids = [
                d
                for d, _ in sorted(
                    zip(ids, scores, strict=True), key=lambda pair: -pair[1]
                )
            ]
        return [lookup[d] for d in ids[:k]]
