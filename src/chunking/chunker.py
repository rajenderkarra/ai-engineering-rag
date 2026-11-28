from enum import Enum

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


class ChunkingStrategy(str, Enum):
    RECURSIVE = "recursive"
    CHARACTER = "character"
    MARKDOWN = "markdown"


MARKDOWN_HEADERS = [("#", "header_1"), ("##", "header_2"), ("###", "header_3")]


def split_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    strategy: ChunkingStrategy | str = ChunkingStrategy.RECURSIVE,
) -> list[Document]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    try:
        selected_strategy = ChunkingStrategy(strategy)
    except (TypeError, ValueError) as error:
        supported_strategies = ", ".join(item.value for item in ChunkingStrategy)
        raise ValueError(
            f"Unsupported chunking strategy {strategy!r}. "
            f"Choose from: {supported_strategies}."
        ) from error

    if selected_strategy is ChunkingStrategy.CHARACTER:
        splitter = CharacterTextSplitter(
            separator="",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
        return splitter.split_documents(documents)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    if selected_strategy is ChunkingStrategy.RECURSIVE:
        return splitter.split_documents(documents)

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=MARKDOWN_HEADERS,
        strip_headers=False,
    )
    sections = [
        Document(
            page_content=section.page_content,
            metadata={**document.metadata, **section.metadata},
        )
        for document in documents
        for section in markdown_splitter.split_text(document.page_content)
    ]
    return splitter.split_documents(sections)
