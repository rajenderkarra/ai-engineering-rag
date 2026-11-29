from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def list_vector_collections(persist_directory: str) -> list[dict[str, Any]]:
    client = chromadb.PersistentClient(path=persist_directory)
    collections = []
    try:
        for collection_ref in client.list_collections():
            collection_name = getattr(collection_ref, "name", collection_ref)
            collection = client.get_collection(name=collection_name)
            # --- Document-Level Details (e.g., File Names / Sources) ---
            if  collection.count() > 0:
                # Fetch only metadatas to avoid loading heavy embeddings or text
                records = collection.get(include=["metadatas"])
                metadatas = records.get("metadatas") or []
                
                # Extract unique file names (keys commonly used: 'source', 'file_name', 'filename')
                unique_files = set()
                for meta in metadatas:
                    if meta:
                        file_val = meta.get("source") or meta.get("file_name") or meta.get("filename")
                        if file_val:
                            unique_files.add(file_val)
            collections.append(
                {
                    "collName": collection.name,
                    "collId": str(collection.id),
                    "collMetadata": collection.metadata,
                    "chunksCount": collection.count(),
                    "fileNames": sorted(unique_files) if collection.count() > 0 else [],
                }
            )
        return collections
    finally:
        client.close()


def delete_vector_collection(collection_name: str, persist_directory: str) -> None:
    client = chromadb.PersistentClient(path=persist_directory)
    try:
        client.delete_collection(name=collection_name)
    finally:
        client.close()


def create_vector_store(
    documents: list[Document],
    embedding_function: Embeddings,
    collection_name: str,
    persist_directory: str,
) -> Chroma:
    if documents:
        return Chroma.from_documents(
            documents=documents,
            embedding=embedding_function,
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=persist_directory,
    )


def remove_vector_store(
    embedding_function: Embeddings,
    collection_name: str,
    persist_directory: str,
) -> None:
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=persist_directory,
    )
    store.delete_collection()
