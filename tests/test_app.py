import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb
from fastapi.testclient import TestClient

from main import build_server
from src.ingestion.loader import load_documents
from src.vectordb.vector_store import list_vector_collections


class LoadDocumentsTests(unittest.TestCase):
    def test_loads_text_and_csv_with_source_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            text_path = Path(temporary_directory) / "notes.txt"
            text_path.write_text("RAG retrieves relevant passages.", encoding="utf-8")
            csv_path = Path(temporary_directory) / "facts.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=["topic", "detail"])
                writer.writeheader()
                writer.writerow({"topic": "RAG", "detail": "Retrieval augmented generation"})

            documents = load_documents([text_path, csv_path])

        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].metadata["source"], "notes.txt")
        self.assertIn("topic: RAG", documents[1].page_content)
        self.assertEqual(documents[1].metadata["row"], 2)

    def test_rejects_unsupported_file_types(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            file_path = Path(temporary_directory) / "image.png"
            file_path.touch()

            with self.assertRaisesRegex(ValueError, "Unsupported file type"):
                load_documents([file_path])


class VectorCollectionApiTests(unittest.TestCase):
    def test_api_lists_collection_metadata_and_vector_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            client = chromadb.PersistentClient(path=temporary_directory)
            collection = client.create_collection(
                name="test_collection",
                metadata={"source": "unit-test"},
            )
            collection.add(
                ids=["passage-1"],
                embeddings=[[0.1, 0.2]],
                metadatas=[{"document": "notes.txt"}],
            )
            client.close()

            with patch("main._database_path", return_value=temporary_directory):
                with TestClient(build_server()) as test_client:
                    response = test_client.get("/api/collections")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload), 1)
        self.assertEqual(payload[0]["collName"], "test_collection")
        self.assertEqual(payload[0]["collMetadata"], {"source": "unit-test"})
        self.assertEqual(payload[0]["chunksCount"], 1)
        self.assertEqual(payload[0]["fileNames"], [])

    def test_lists_no_collections_as_empty_list(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.assertEqual(list_vector_collections(temporary_directory), [])

    def test_api_deletes_collection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            client = chromadb.PersistentClient(path=temporary_directory)
            client.create_collection(name="remove_me")
            client.close()

            with patch("main._database_path", return_value=temporary_directory):
                with TestClient(build_server()) as test_client:
                    response = test_client.delete("/api/collections/remove_me")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"deleted": "remove_me"})
            self.assertEqual(list_vector_collections(temporary_directory), [])

    def test_api_returns_404_for_missing_collection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("main._database_path", return_value=temporary_directory):
                with TestClient(build_server()) as test_client:
                    response = test_client.delete("/api/collections/missing")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Collection 'missing' not found.")


if __name__ == "__main__":
    unittest.main()
