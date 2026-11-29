from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from src.chunking.chunker import split_documents
from src.domain.models import IndexingResult
from src.embeddings.embedder import create_embeddings
from src.ingestion.loader import load_documents
from src.vectordb.vector_store import create_vector_store, remove_vector_store


class IngestionService:
    """Coordinates loading, chunking, and persisting uploaded documents."""

    def __init__(self, config: dict[str, Any], database_path: str) -> None:
        self.config = config
        self.database_path = database_path

    def index_documents(
        self,
        files: list[str] | None,
        previous_collection: str | None = None,
    ) -> IndexingResult:
        """Index supported files and replace a previous session collection if supplied."""
        if not files:
            raise ValueError("Choose one or more PDF, TXT, Markdown, or CSV files first.")

        documents = load_documents(files)
        chunks = split_documents(
            documents,
            chunk_size=int(self.config["chunking"]["chunk_size"]),
            chunk_overlap=int(self.config["chunking"]["chunk_overlap"]),
            strategy=self.config["chunking"].get("strategy", "recursive"),
        )
        if not chunks:
            raise ValueError("No readable text was found in the selected files.")

        embeddings = create_embeddings(self.config["embeddings"]["model_name"])
        collection_name = self._collection_name()
        create_vector_store(
            chunks,
            embeddings,
            collection_name=collection_name,
            persist_directory=self.database_path,
        )
        if previous_collection:
            remove_vector_store(
                embeddings,
                collection_name=previous_collection,
                persist_directory=self.database_path,
            )

        logging.info("Indexed %s files into %s passages.", len(files), len(chunks))
        return IndexingResult(collection_name, len(files), len(chunks))

    def _collection_name(self) -> str:
        prefix = str(self.config["vector_store"].get("collection_prefix", "rag"))
        safe_prefix = "".join(char if char.isalnum() or char in "-_" else "_" for char in prefix)
        return f"{safe_prefix}_{uuid4().hex}"
