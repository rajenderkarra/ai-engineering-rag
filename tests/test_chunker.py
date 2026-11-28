import unittest

from langchain_core.documents import Document

from src.chunking.chunker import ChunkingStrategy, split_documents


class SplitDocumentsTests(unittest.TestCase):
    def test_character_strategy_uses_fixed_size_windows_and_preserves_metadata(self):
        source = Document(page_content="abcdefghij", metadata={"source": "notes.txt"})

        chunks = split_documents(
            [source],
            chunk_size=4,
            chunk_overlap=1,
            strategy=ChunkingStrategy.CHARACTER,
        )

        self.assertEqual([chunk.page_content for chunk in chunks], ["abcd", "defg", "ghij"])
        self.assertTrue(all(chunk.metadata["source"] == "notes.txt" for chunk in chunks))
        self.assertEqual([chunk.metadata["start_index"] for chunk in chunks], [0, 3, 6])

    def test_markdown_strategy_preserves_source_and_heading_metadata(self):
        source = Document(
            page_content=(
                "# Overview\n"
                "This is introductory text for the document.\n"
                "## Details\n"
                "This section contains enough content to be split into multiple chunks."
            ),
            metadata={"source": "guide.md"},
        )

        chunks = split_documents([source], chunk_size=32, chunk_overlap=4, strategy="markdown")

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(chunk.page_content) <= 32 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["source"] == "guide.md" for chunk in chunks))
        details_chunks = [chunk for chunk in chunks if "header_2" in chunk.metadata]
        self.assertTrue(details_chunks)
        self.assertTrue(all(chunk.metadata["header_2"] == "Details" for chunk in details_chunks))

    def test_recursive_strategy_remains_the_default(self):
        source = Document(page_content="first paragraph\n\nsecond paragraph")

        default_chunks = split_documents([source], chunk_size=20, chunk_overlap=2)
        explicit_chunks = split_documents(
            [source],
            chunk_size=20,
            chunk_overlap=2,
            strategy=ChunkingStrategy.RECURSIVE,
        )

        self.assertEqual(
            [chunk.page_content for chunk in default_chunks],
            [chunk.page_content for chunk in explicit_chunks],
        )

    def test_rejects_unknown_strategy(self):
        with self.assertRaisesRegex(ValueError, "Unsupported chunking strategy"):
            split_documents([], strategy="unknown")


if __name__ == "__main__":
    unittest.main()
