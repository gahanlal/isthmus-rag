"""Select seed-centered evidence within a caller-defined serialized token budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from isthmus.models import Chunk, RetrievalResult


def budget_neighborhoods(
    result: RetrievalResult,
    budget: int,
    token_count: Callable[[tuple[Chunk, ...]], int],
) -> tuple[Chunk, ...]:
    """Keep ranked seed neighborhoods, retaining document order within each group.

    The callback must count the complete serialized evidence, including metadata.
    Only chunks already selected by the pipeline are considered.
    """
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("Evidence budget must be non-negative.")

    def size(chunks: tuple[Chunk, ...]) -> int:
        count = token_count(chunks)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Evidence token counter must return a non-negative integer.")
        return count

    if size(()) > budget:
        raise ValueError("Evidence budget cannot hold an empty context.")

    candidates = {chunk.id: chunk for chunk in result.context}
    seeds = list({
        hit.chunk.id: candidates[hit.chunk.id]
        for hit in sorted(result.global_hits, key=lambda hit: hit.rank)
        if hit.chunk.id in candidates
    }.values())
    groups: dict[str, list[Chunk]] = {seed.id: [] for seed in seeds}
    unseeded: list[Chunk] = []
    for chunk in result.context:
        nearby = [seed for seed in seeds if seed.document_id == chunk.document_id]
        if not nearby:
            unseeded.append(chunk)
            continue
        nearest = min(nearby, key=lambda seed: (
            abs(seed.sequence_number - chunk.sequence_number),
            seeds.index(seed),
        ))
        groups[nearest.id].append(chunk)

    selected: dict[str, Chunk] = {}

    def ordered() -> tuple[Chunk, ...]:
        ordered_chunks = []
        for seed in seeds:
            ordered_chunks.extend(sorted(
                (selected[chunk.id] for chunk in groups[seed.id] if chunk.id in selected),
                key=lambda chunk: chunk.sequence_number,
            ))
        ordered_chunks.extend(selected[chunk.id] for chunk in unseeded if chunk.id in selected)
        return tuple(ordered_chunks)

    def add_within_budget(chunk: Chunk) -> None:
        selected[chunk.id] = chunk
        if size(ordered()) <= budget:
            return
        words = chunk.content.split()
        low, high, best = 1, len(words) - 1, None
        while low <= high:
            middle = (low + high) // 2
            selected[chunk.id] = replace(
                chunk, content=" ".join(words[:middle]), token_count=0, content_hash="", embedding=()
            )
            if size(ordered()) <= budget:
                best = selected[chunk.id]
                low = middle + 1
            else:
                high = middle - 1
        if best is None:
            del selected[chunk.id]
        else:
            selected[chunk.id] = best

    for seed in seeds:
        group = sorted(groups[seed.id], key=lambda chunk: (
            abs(chunk.sequence_number - seed.sequence_number),
            chunk.sequence_number,
        ))
        for chunk in group:
            add_within_budget(chunk)
    for chunk in unseeded:
        add_within_budget(chunk)
    return ordered()
