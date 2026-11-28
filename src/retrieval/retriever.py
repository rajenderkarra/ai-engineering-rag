from langchain_chroma import Chroma
from langchain_core.documents import Document


def retrieve_context(
    vector_store: Chroma,
    question: str,
    top_k: int = 4,
) -> tuple[str, list[Document]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    documents = vector_store.similarity_search(question, k=top_k)
    if not documents:
        return "", []

    passages = []
    for document in documents:
        source = document.metadata.get("source", "unknown source")
        page = document.metadata.get("page")
        row = document.metadata.get("row")
        if isinstance(page, int):
            location = f"{source}, page {page + 1}"
        elif isinstance(row, int):
            location = f"{source}, row {row}"
        else:
            location = source
        passages.append(f"[Source: {location}]\n{document.page_content}")
    return "\n\n".join(passages), documents
