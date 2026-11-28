from __future__ import annotations

import logging
from uuid import uuid4

import fastapi
import gradio as gr
import uvicorn
from dotenv import load_dotenv

from src.api.routes import create_api_router
from src.chunking.chunker import split_documents
from src.embeddings.embedder import create_embeddings
from src.ingestion.loader import load_documents
from src.llm.llm_client import create_chat_model
from src.prompts.prompt_templates import create_rag_prompt
from src.retrieval.retriever import retrieve_context
from src.utils.helpers import load_config, project_path
from src.vectordb.vector_store import create_vector_store, remove_vector_store

load_dotenv(project_path(".env"))
CONFIG = load_config()
logging.basicConfig(
    filename=project_path("logs/app.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


def _collection_name() -> str:
    prefix = str(CONFIG["vector_store"].get("collection_prefix", "rag"))
    safe_prefix = "".join(char if char.isalnum() or char in "-_" else "_" for char in prefix)
    return f"{safe_prefix}_{uuid4().hex}"


def _database_path() -> str:
    return str(project_path(CONFIG["vector_store"]["persist_directory"]))


def index_documents(files: list[str] | None, previous_collection: str | None) -> tuple[str, str]:
    if not files:
        raise gr.Error("Choose one or more PDF, TXT, Markdown, or CSV files first.")

    print(f"previous_collection: {previous_collection}")

    documents = load_documents(files)
    chunks = split_documents(
        documents,
        chunk_size=int(CONFIG["chunking"]["chunk_size"]),
        chunk_overlap=int(CONFIG["chunking"]["chunk_overlap"]),
        strategy=CONFIG["chunking"].get("strategy", "recursive"),
    )
    if not chunks:
        raise gr.Error("No readable text was found in the selected files.")

    embeddings = create_embeddings(CONFIG["embeddings"]["model_name"])
    collection_name = _collection_name()
    print(f"collection_name: {collection_name}")
    create_vector_store(
        chunks,
        embeddings,
        collection_name=collection_name,
        persist_directory=_database_path(),
    )

    if previous_collection:
        remove_vector_store(
            embeddings,
            collection_name=previous_collection,
            persist_directory=_database_path(),
        )

    logging.info("Indexed %s files into %s passages.", len(files), len(chunks))
    return (
        f"Indexed {len(files)} file(s) into {len(chunks)} searchable passages. You can ask a question now.",
        collection_name,
    )


def answer_question(
    question: str,
    history: list[dict[str, str]] | None,
    collection_name: str | None,
) -> tuple[list[dict[str, str]], str]:
    conversation = list(history or [])
    question = (question or "").strip()
    if not question:
        return conversation, ""

    conversation.append({"role": "user", "content": question})
    if not collection_name:
        conversation.append({"role": "assistant", "content": "Upload documents before asking a question."})
        return conversation, ""

    embeddings = create_embeddings(CONFIG["embeddings"]["model_name"])
    store = create_vector_store(
        [],
        embeddings,
        collection_name=collection_name,
        persist_directory=_database_path(),
    )
    context, _ = retrieve_context(
        store,
        question,
        top_k=int(CONFIG["retrieval"]["top_k"]),
    )
    model = create_chat_model(CONFIG["llm"])
    response = (create_rag_prompt() | model).invoke({"context": context, "question": question})
    logging.info("Answered a question using collection %s.", collection_name)
    conversation.append({"role": "assistant", "content": str(response.content)})
    return conversation, ""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Document RAG Assistant") as demo:
        gr.Markdown(
            "# Document RAG Assistant\n"
            "Upload documents, then ask questions answered from their contents."
        )
        session_collection = gr.State(value=None)

        with gr.Row():
            uploads = gr.File(
                label="Upload documents",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md", ".csv"],
                type="filepath",
            )
            index_button = gr.Button("Index documents", variant="primary")
        status = gr.Markdown("Supported formats: PDF, TXT, Markdown, and CSV.")
        chatbot = gr.Chatbot(label="Conversation", height=440)
        with gr.Row():
            question = gr.Textbox(
                label="Question",
                placeholder="Ask a question about your uploaded documents...",
                scale=5,
            )
            ask_button = gr.Button("Ask", variant="primary", scale=1)

        index_button.click(
            fn=index_documents,
            inputs=[uploads, session_collection],
            outputs=[status, session_collection],
        )
        question.submit(
            fn=answer_question,
            inputs=[question, chatbot, session_collection],
            outputs=[chatbot, question],
        )
        ask_button.click(
            fn=answer_question,
            inputs=[question, chatbot, session_collection],
            outputs=[chatbot, question],
        )
    return demo


def build_server() -> fastapi.FastAPI:
    app = fastapi.FastAPI(title="Document RAG Assistant API")
    app.include_router(create_api_router(_database_path()))
    return gr.mount_gradio_app(app, build_app(), path="/")


if __name__ == "__main__":
    gradio_settings = CONFIG["gradio"]
    uvicorn.run(
        build_server(),
        host=gradio_settings["server_name"],
        port=int(gradio_settings["server_port"]),
    )
