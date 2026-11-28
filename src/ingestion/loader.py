from __future__ import annotations

import csv
from pathlib import Path

from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


def load_documents(file_paths: list[str | Path]) -> list[Document]:
    """Load supported files into LangChain documents with source metadata."""
    documents: list[Document] = []
    for file_path in file_paths:
        path = Path(file_path)
        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(f"Unsupported file type '{extension or '(none)'}' for {path.name}. Use {supported}.")

        if extension == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader

            loaded = PyPDFLoader(str(path)).load()
            for document in loaded:
                document.metadata["source"] = path.name
            documents.extend(loaded)
        elif extension == ".csv":
            documents.extend(_load_csv(path))
        else:
            text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
            if text:
                documents.append(Document(page_content=text, metadata={"source": path.name}))

    if not documents:
        raise ValueError("No readable text was found in the selected files.")
    return documents


def _load_csv(path: Path) -> list[Document]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    return [
        Document(
            page_content="\n".join(f"{key}: {value}" for key, value in row.items() if value),
            metadata={"source": path.name, "row": row_number},
        )
        for row_number, row in enumerate(rows, start=2)
        if any(value for value in row.values())
    ]
