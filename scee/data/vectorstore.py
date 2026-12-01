"""Vector index for retrieval-augmented generation and content similarity.

The synopsis specifies Pinecone. `LocalVectorIndex` provides the same
upsert/query contract using a TF-IDF + cosine-similarity model built with numpy,
so retrieval works offline with no API key and no model download.
`PineconeIndex` is the managed-service adapter.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "i", "in", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "that", "the", "their", "there", "these", "this", "to",
    "was", "we", "what", "when", "where", "which", "who", "will", "with", "you",
    "your", "am", "any", "about", "if", "so", "than", "then", "they", "but",
}

# Light stemming: enough to match "registration"/"register", "events"/"event".
_SUFFIXES = ("ations", "ation", "ingly", "edly", "ings", "ing", "ies", "ers",
             "er", "ed", "es", "s", "ly")


def tokenize(text: str, stem: bool = True) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if raw in _STOPWORDS or len(raw) < 2:
            continue
        tokens.append(_stem(raw) if stem else raw)
    return tokens


_STEM_CAP = 6


def _stem(word: str) -> str:
    """Suffix strip followed by a fixed-length truncation.

    Truncation is what makes morphological variants collide reliably
    ("registration" -> "regist" <- "register") without shipping a full
    Porter implementation.
    """
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word[:_STEM_CAP]


def _sublinear_tf(counts: np.ndarray) -> np.ndarray:
    """1 + log(tf) for non-zero terms, 0 elsewhere."""
    out = np.zeros_like(counts, dtype=np.float32)
    mask = counts > 0
    np.log(counts, out=out, where=mask)
    out = np.where(mask, out + 1.0, 0.0)
    return out.astype(np.float32)


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Match:
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorIndex(Protocol):
    def upsert(self, documents: Iterable[Document]) -> None: ...
    def query(self, text: str, top_k: int = 5, where: Optional[dict] = None) -> list[Match]: ...
    def clear(self) -> None: ...
    def __len__(self) -> int: ...


class LocalVectorIndex:
    """TF-IDF vector index with cosine similarity.

    Vocabulary and IDF weights are rebuilt lazily after an upsert, which keeps
    the index correct for the corpus sizes a single campus produces (thousands
    of events, FAQs and policy docs).
    """

    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._order: list[str] = []
        self._vocab: dict[str, int] = {}
        self._matrix: Optional[np.ndarray] = None
        self._idf: Optional[np.ndarray] = None
        self._dirty = True
        self._lock = threading.RLock()

    # -- write path --------------------------------------------------------- #
    def upsert(self, documents: Iterable[Document]) -> None:
        with self._lock:
            for doc in documents:
                if doc.doc_id not in self._docs:
                    self._order.append(doc.doc_id)
                self._docs[doc.doc_id] = doc
            self._dirty = True

    def delete(self, doc_id: str) -> None:
        with self._lock:
            if self._docs.pop(doc_id, None) is not None:
                self._order = [d for d in self._order if d != doc_id]
                self._dirty = True

    def clear(self) -> None:
        with self._lock:
            self._docs.clear()
            self._order.clear()
            self._vocab.clear()
            self._matrix = None
            self._idf = None
            self._dirty = True

    def __len__(self) -> int:
        return len(self._docs)

    # -- index build -------------------------------------------------------- #
    def _rebuild(self) -> None:
        tokenized = {doc_id: tokenize(self._docs[doc_id].text) for doc_id in self._order}
        vocab: dict[str, int] = {}
        for tokens in tokenized.values():
            for token in tokens:
                vocab.setdefault(token, len(vocab))

        n_docs, n_terms = len(self._order), len(vocab)
        if n_docs == 0 or n_terms == 0:
            self._vocab, self._matrix, self._idf, self._dirty = vocab, None, None, False
            return

        counts = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row, doc_id in enumerate(self._order):
            for token in tokenized[doc_id]:
                counts[row, vocab[token]] += 1.0

        df = (counts > 0).sum(axis=0).astype(np.float32)
        idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        tf = _sublinear_tf(counts)
        matrix = tf * idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms == 0, 1.0, norms)

        self._vocab, self._matrix, self._idf, self._dirty = vocab, matrix, idf, False

    def _vectorize(self, text: str) -> Optional[np.ndarray]:
        if self._matrix is None or self._idf is None:
            return None
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        hits = 0
        for token in tokenize(text):
            index = self._vocab.get(token)
            if index is not None:
                vec[index] += 1.0
                hits += 1
        if hits == 0:
            return None
        vec = _sublinear_tf(vec) * self._idf
        norm = float(np.linalg.norm(vec))
        return None if norm == 0 else vec / norm

    # -- read path ---------------------------------------------------------- #
    def query(self, text: str, top_k: int = 5, where: Optional[dict] = None) -> list[Match]:
        with self._lock:
            if self._dirty:
                self._rebuild()
            query_vec = self._vectorize(text)
            if query_vec is None or self._matrix is None:
                return []
            scores = self._matrix @ query_vec

            candidates = range(len(self._order))
            if where:
                candidates = [
                    i for i in candidates
                    if all(self._docs[self._order[i]].metadata.get(k) == v for k, v in where.items())
                ]
            ranked = sorted(candidates, key=lambda i: float(scores[i]), reverse=True)

            matches: list[Match] = []
            for i in ranked[: max(top_k, 0)]:
                score = float(scores[i])
                if score <= 0.0:
                    continue
                doc = self._docs[self._order[i]]
                matches.append(
                    Match(doc_id=doc.doc_id, score=round(score, 4), text=doc.text,
                          metadata=dict(doc.metadata))
                )
            return matches

    def similar_to(self, doc_id: str, top_k: int = 5) -> list[Match]:
        """Content-based neighbours - used by the recommender cold-start path."""
        doc = self._docs.get(doc_id)
        if doc is None:
            return []
        return [m for m in self.query(doc.text, top_k=top_k + 1) if m.doc_id != doc_id][:top_k]


class PineconeIndex:  # pragma: no cover - requires managed service credentials
    """Managed-vector-database adapter with the same contract."""

    def __init__(self, api_key: str, index_name: str, embedder) -> None:
        from pinecone import Pinecone  # type: ignore

        self._index = Pinecone(api_key=api_key).Index(index_name)
        self._embedder = embedder
        self._count = 0

    def upsert(self, documents: Iterable[Document]) -> None:
        vectors = [
            (d.doc_id, self._embedder(d.text), {**d.metadata, "text": d.text}) for d in documents
        ]
        if vectors:
            self._index.upsert(vectors=vectors)
            self._count += len(vectors)

    def query(self, text: str, top_k: int = 5, where: Optional[dict] = None) -> list[Match]:
        result = self._index.query(
            vector=self._embedder(text), top_k=top_k, include_metadata=True, filter=where or None
        )
        return [
            Match(
                doc_id=m["id"],
                score=float(m["score"]),
                text=m.get("metadata", {}).get("text", ""),
                metadata=m.get("metadata", {}),
            )
            for m in result.get("matches", [])
        ]

    def clear(self) -> None:
        self._index.delete(delete_all=True)
        self._count = 0

    def __len__(self) -> int:
        return self._count


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom == 0 else float(np.dot(a, b) / denom)


def build_index(backend: str = "local", **kwargs: Any) -> VectorIndex:
    if backend == "pinecone":
        try:
            return PineconeIndex(**kwargs)
        except Exception:
            pass
    return LocalVectorIndex()


__all__ = [
    "Document", "LocalVectorIndex", "Match", "PineconeIndex", "VectorIndex",
    "build_index", "cosine", "tokenize",
]
