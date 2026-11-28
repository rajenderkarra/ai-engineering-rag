from typing import Any

from chromadb.errors import NotFoundError
from fastapi import APIRouter, HTTPException

from src.vectordb.vector_store import delete_vector_collection, list_vector_collections


def create_api_router(persist_directory: str) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/collections")
    def get_collections() -> list[dict[str, Any]]:
        return list_vector_collections(persist_directory)

    @router.delete("/collections/{collection_name}")
    def delete_collection(collection_name: str) -> dict[str, str]:
        try:
            delete_vector_collection(collection_name, persist_directory)
        except NotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_name}' not found.",
            ) from error
        return {"deleted": collection_name}

    return router
