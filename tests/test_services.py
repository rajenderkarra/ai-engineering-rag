import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from src.application.ingestion_service import IngestionService
from src.application.rag_service import RAGService


CONFIG = {
    "chunking": {"chunk_size": 100, "chunk_overlap": 10, "strategy": "recursive"},
    "embeddings": {"model_name": "test-embeddings"},
    "vector_store": {"collection_prefix": "test rag"},
    "retrieval": {"top_k": 2},
    "llm": {"model": "test-model", "temperature": 0},
}


class IngestionServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = IngestionService(CONFIG, "test-db")

    def test_rejects_empty_file_list(self):
        with self.assertRaisesRegex(ValueError, "Choose one or more"):
            self.service.index_documents([])

    @patch("src.application.ingestion_service.remove_vector_store")
    @patch("src.application.ingestion_service.create_vector_store")
    @patch("src.application.ingestion_service.create_embeddings", return_value="embeddings")
    @patch("src.application.ingestion_service.split_documents")
    @patch("src.application.ingestion_service.load_documents")
    def test_indexes_documents_with_existing_components(
        self, load, split, embeddings, create_store, remove_store
    ):
        load.return_value = [Document(page_content="source text")]
        split.return_value = [Document(page_content="chunk")]

        result = self.service.index_documents(["notes.txt"], previous_collection="old")

        self.assertEqual(result.file_count, 1)
        self.assertEqual(result.chunk_count, 1)
        self.assertTrue(result.collection_name.startswith("test_rag_"))
        create_store.assert_called_once()
        remove_store.assert_called_once_with(
            "embeddings", collection_name="old", persist_directory="test-db"
        )

    @patch("src.application.ingestion_service.split_documents", return_value=[])
    @patch("src.application.ingestion_service.load_documents", return_value=[Document(page_content="text")])
    def test_rejects_documents_that_produce_no_chunks(self, _load, _split):
        with self.assertRaisesRegex(ValueError, "No readable text"):
            self.service.index_documents(["empty.txt"])


class RAGServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = RAGService(CONFIG, "test-db")

    def test_rejects_empty_question(self):
        with self.assertRaisesRegex(ValueError, "Ask a question"):
            self.service.answer_question("  ", "collection")

    def test_rejects_missing_collection(self):
        with self.assertRaisesRegex(ValueError, "Upload documents"):
            self.service.answer_question("What is RAG?", None)

    @patch("src.application.rag_service.create_rag_prompt")
    @patch("src.application.rag_service.create_chat_model")
    @patch("src.application.rag_service.retrieve_context")
    @patch("src.application.rag_service.create_vector_store")
    @patch("src.application.rag_service.create_embeddings", return_value="embeddings")
    def test_answers_with_existing_components(
        self, embeddings, create_store, retrieve, create_model, create_prompt
    ):
        retrieve.return_value = (
            "[Source: notes.txt]\\nRAG retrieves context.",
            [Document(page_content="RAG retrieves context.", metadata={"source": "notes.txt"})],
        )
        chain = MagicMock()
        create_prompt.return_value.__or__.return_value = chain
        chain.invoke.return_value = MagicMock(content="RAG retrieves context before generating.")

        result = self.service.answer_question("What does RAG do?", "collection")

        self.assertEqual(result.answer, "RAG retrieves context before generating.")
        self.assertEqual(result.sources, [{"source": "notes.txt"}])
        create_store.assert_called_once()
        create_model.assert_called_once_with(CONFIG["llm"])


if __name__ == "__main__":
    unittest.main()
