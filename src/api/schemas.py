from typing import Any

from pydantic import BaseModel


class CollectionResponse(BaseModel):
    """Persisted collection details returned by the collection API."""

    collName: str
    collId: str
    collMetadata: dict[str, Any] | None = None
    chunksCount: int
    fileNames: list[str]


class DeleteCollectionResponse(BaseModel):
    deleted: str
