"""Combine lexical BM25 and dense vector rankings for hybrid retrieval."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from math import log
import re

from isthmus.models import Chunk, SearchHit
from isthmus.query import _STOP_WORDS

_TOKEN_PATTERN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)+|[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    """Tokenize for BM25, keeping clause numbers and amounts such as 7, 2.5 and 1,000."""
    return [
        token.replace(",", "")
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOP_WORDS and (len(token) > 1 or token.isdigit())
    ]


class BM25HybridSearch:
    """Rank lexical and vector candidates with reciprocal-rank fusion."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        """Build BM25 token postings for the indexed chunks."""
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.lengths: dict[str, int] = {}
        for chunk in self.chunks.values():
            frequencies = Counter(_tokens(chunk.content))
            self.lengths[chunk.id] = sum(frequencies.values())
            for token, count in frequencies.items():
                self.postings[token].append((chunk.id, count))
        self.average_length = sum(self.lengths.values()) / max(1, len(self.lengths))

    def rank_scored(
        self,
        query: str,
        dense_hits: Iterable[SearchHit],
        limit: int,
    ) -> tuple[tuple[Chunk, float], ...]:
        """Return fused chunks and their raw reciprocal-rank-fusion scores."""
        if limit <= 0 or not self.chunks:
            return ()

        bm25_scores: dict[str, float] = defaultdict(float)
        corpus_size = len(self.chunks)
        for token in dict.fromkeys(_tokens(query)):
            postings = self.postings.get(token, ())
            if not postings:
                continue
            inverse_frequency = log(
                1 + (corpus_size - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for chunk_id, frequency in postings:
                normalized_length = self.lengths[chunk_id] / max(self.average_length, 1)
                bm25_scores[chunk_id] += (
                    inverse_frequency
                    * frequency
                    * 2.2
                    / (frequency + 1.2 * (0.25 + 0.75 * normalized_length))
                )

        lexical_ids = sorted(
            bm25_scores,
            key=lambda chunk_id: (-bm25_scores[chunk_id], chunk_id),
        )[:limit]
        fused_scores: dict[str, float] = defaultdict(float)
        for rank, chunk_id in enumerate(lexical_ids, start=1):
            fused_scores[chunk_id] += 1 / (60 + rank)
        for rank, hit in enumerate(dense_hits, start=1):
            if hit.chunk.id in self.chunks:
                fused_scores[hit.chunk.id] += 1 / (60 + rank)

        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: (-fused_scores[chunk_id], chunk_id),
        )[:limit]
        return tuple(
            (self.chunks[chunk_id], fused_scores[chunk_id])
            for chunk_id in ranked_ids
        )

    def rank(
        self,
        query: str,
        dense_hits: Iterable[SearchHit],
        limit: int,
    ) -> tuple[Chunk, ...]:
        """Return the fused lexical/vector ranking as chunks."""
        return tuple(
            chunk for chunk, _score in self.rank_scored(query, dense_hits, limit)
        )
