from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IndexingResult:
    """Summary of a completed document-indexing operation."""

    collection_name: str
    file_count: int
    chunk_count: int


@dataclass(frozen=True)
class AnswerResult:
    """Answer and metadata for the passages used to produce it."""

    answer: str
    sources: list[dict[str, Any]]
