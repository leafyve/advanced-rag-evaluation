"""Chunk boundaries are half-open word offsets within the source abstract."""

import re
from dataclasses import dataclass
import numpy as np
from .data import Document


@dataclass(frozen=True)
class Chunk:
    doc: str
    start: int
    end: int
    text: str
    metadata: dict

    @property
    def id(self):
        return f"{self.doc}:{self.start}-{self.end}"


def recursive_ends(words, size, overlap, level=0, start=0):
    """Split oversized segments at successively weaker separators."""
    separators = (r"[.!?]$", r"[;:]$", r",$")
    if len(words) <= size - overlap or level == len(separators):
        return [start + len(words)]
    ends = []
    prev = 0
    for i, w in enumerate(words, 1):
        if i == len(words) or re.search(separators[level], w):
            ends.extend(
                recursive_ends(words[prev:i], size, overlap, level + 1, start + prev)
            )
            prev = i
    return ends


def split(
    docs: list[Document], method: str, size: int, overlap: int, encode=None
) -> list[Chunk]:
    if not 0 <= overlap < size or method not in {
        "fixed",
        "sentence",
        "recursive",
        "semantic",
    }:
        raise ValueError("Invalid chunk configuration")
    records = []
    sentences = []
    for doc in docs:
        words = doc.text.split()
        ends = [
            i
            for i, w in enumerate(words, 1)
            if re.search(r'[.!?][")]?$', w) or i == len(words)
        ]
        if method == "recursive":
            ends = recursive_ends(words, size, overlap)
        records.append((doc, words, ends, len(sentences)))
        if method == "semantic":
            sentences.extend(" ".join(words[a:b]) for a, b in zip([0] + ends, ends))
    if sentences:
        vectors = encode(sentences)
    output = []
    for doc, words, ends, offset in records:
        strengths = {}
        if method == "semantic":
            for j, end in enumerate(ends[:-1], offset):
                strengths[end] = 1 - float(np.dot(vectors[j], vectors[j + 1]))
        start = 0
        while start < len(words):
            limit = min(start + size, len(words))
            stop = limit
            if method != "fixed" and limit < len(words):
                candidates = [e for e in ends if start + overlap < e <= limit]
                if method == "semantic":
                    # Favor large topic changes while discouraging tiny fragments.
                    candidates = [e for e in candidates if e - start >= size / 2]
                    if candidates:
                        stop = max(
                            candidates,
                            key=lambda e: strengths[e] + 0.25 * (e - start) / size,
                        )
                elif candidates:
                    stop = max(candidates)
            text = (doc.title + "\n" + " ".join(words[start:stop])).strip()
            output.append(Chunk(doc.id, start, stop, text, doc.metadata))
            if stop == len(words):
                break
            start = stop - overlap
    return output
