"""Two exact dense adapters. Both return the highest-scoring chunk of each paper."""

from dataclasses import asdict
from uuid import uuid5, NAMESPACE_URL
import faiss
import numpy as np
from rag.chunks import Chunk
from rag.search import BM25, fusion


def validate(chunks, vectors, dim):
    if len(chunks) != len({c.id for c in chunks}) or vectors.shape != (
        len(chunks),
        dim,
    ):
        raise ValueError("Duplicate chunk or vector shape mismatch")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Unit vectors required")


def unique_papers(k, count, lookup):
    if k <= 0:
        raise ValueError("Positive k required")
    size = min(k * 4, count)
    while size:
        papers = {}
        hits = lookup(size)
        for c in hits:
            papers.setdefault(c.doc, c)
            if len(papers) == k:
                break
        # FAISS filters after search. A short filtered list can hide later matches.
        if len(papers) == k or size == count:
            return list(papers.values())
        size = min(count, size * 2)
    return []


class Flat:
    def __init__(self, chunks, vectors):
        validate(chunks, vectors, vectors.shape[1])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = chunks

    def find(self, query, k, metadata=None):
        def lookup(size):
            ids = self.index.search(query[None, :], size)[1][0]
            return [
                self.chunks[i]
                for i in ids
                if not metadata
                or all(
                    self.chunks[i].metadata.get(key) == v for key, v in metadata.items()
                )
            ]

        return unique_papers(k, len(self.chunks), lookup)


def point_id(c):
    return str(uuid5(NAMESPACE_URL, "scifact/" + c.id))


class Persistent:
    """Embedded Qdrant. One writer, one local collection handle at a time."""

    def __init__(self, path, dim, name="scifact_minilm_l6_v2"):
        from qdrant_client import QdrantClient, models

        self.client = QdrantClient(path=str(path))
        self.m = models
        self.name = name
        self.dim = dim
        try:
            if not self.client.collection_exists(name):
                self.client.create_collection(
                    name,
                    vectors_config=models.VectorParams(
                        size=dim, distance=models.Distance.DOT
                    ),
                )
            schema = self.client.get_collection(name).config.params.vectors
            if schema.size != dim or schema.distance != models.Distance.DOT:
                raise ValueError("Incompatible collection")
            self.size = self.count()
        except Exception:
            self.client.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.client.close()

    def count(self):
        return self.client.count(self.name, exact=True).count

    def _filter(self, fields):
        return self.m.Filter(
            must=[
                self.m.FieldCondition(key=k, match=self.m.MatchValue(value=v))
                for k, v in fields.items()
            ]
        )

    def ingest(self, chunks, vectors, batch=256):
        validate(chunks, vectors, self.dim)
        if batch < 1:
            raise ValueError("Invalid batch")
        for offset in range(0, len(chunks), batch):
            part = chunks[offset : offset + batch]
            self.client.upsert(
                self.name,
                points=self.m.Batch(
                    ids=[point_id(c) for c in part],
                    vectors=vectors[offset : offset + batch].tolist(),
                    payloads=[asdict(c) for c in part],
                ),
                wait=True,
            )
        self.size = self.count()

    def replace(self, doc, chunks, vectors):
        if not chunks or any(c.doc != doc for c in chunks):
            raise ValueError("Expected chunks of one document")
        validate(chunks, vectors, self.dim)
        self.ingest(chunks, vectors)
        stale = self._filter({"doc": doc})
        stale.must_not = [self.m.HasIdCondition(has_id=[point_id(c) for c in chunks])]
        self.client.delete(self.name, points_selector=stale, wait=True)
        self.size = self.count()

    def delete(self, doc):
        self.client.delete(
            self.name, points_selector=self._filter({"doc": doc}), wait=True
        )
        self.size = self.count()

    def find(self, query, k, metadata=None):
        filt = (
            self._filter({"metadata." + key: v for key, v in metadata.items()})
            if metadata
            else None
        )

        def lookup(size):
            points = self.client.query_points(
                self.name,
                query=query.tolist(),
                limit=size,
                query_filter=filt,
                search_params=self.m.SearchParams(exact=True),
                with_payload=True,
                with_vectors=False,
            ).points
            return [Chunk(**hit.payload) for hit in points]

        return unique_papers(k, self.size, lookup)


class Hybrid:
    """Use either backend with the same BM25-first passage policy as Phase 1."""

    def __init__(self, chunks, backend, encoder):
        self.bm = BM25([c.text for c in chunks])
        self.chunks, self.backend, self.encoder = chunks, backend, encoder

    def retrieve(self, q, k):
        if k < 1:
            raise ValueError("Positive k required")
        if not q.strip():
            return []
        depth = max(k, 30)
        sparse = {}
        for j in self.bm.rank(q):
            c = self.chunks[j]
            sparse.setdefault(c.doc, c)
            if len(sparse) == depth:
                break
        dense = {
            c.doc: c for c in self.backend.find(self.encoder.encode([q])[0], depth)
        }
        combined = {**dense, **sparse}
        return [combined[d] for d in fusion([sparse, dense], 60)[:k]]
