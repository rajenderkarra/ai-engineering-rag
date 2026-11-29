from __future__ import annotations

import logging
from typing import Any

from src.domain.models import AnswerResult
from src.embeddings.embedder import create_embeddings
from src.llm.llm_client import create_chat_model
from src.prompts.prompt_templates import create_rag_prompt
from src.retrieval.retriever import retrieve_context
from src.vectordb.vector_store import create_vector_store


class RAGService:
    """Coordinates retrieval and grounded answer generation."""

    def __init__(self, config: dict[str, Any], database_path: str) -> None:
        self.config = config
        self.database_path = database_path

    def answer_question(self, question: str, collection_name: str | None) -> AnswerResult:
        """Answer a non-empty question using the selected persisted collection."""
        normalized_question = (question or "").strip()
        if not normalized_question:
            raise ValueError("Ask a question before submitting.")
        if not collection_name:
            raise ValueError("Upload documents before asking a question.")

        embeddings = create_embeddings(self.config["embeddings"]["model_name"])
        store = create_vector_store(
            [],
            embeddings,
            collection_name=collection_name,
            persist_directory=self.database_path,
        )
        context, documents = retrieve_context(
            store,
            normalized_question,
            top_k=int(self.config["retrieval"]["top_k"]),
        )
        model = create_chat_model(self.config["llm"])
        response = (create_rag_prompt() | model).invoke(
            {"context": context, "question": normalized_question}
        )
        logging.info("Answered a question using collection %s.", collection_name)
        sources = [dict(document.metadata) for document in documents]
        return AnswerResult(answer=str(response.content), sources=sources)
