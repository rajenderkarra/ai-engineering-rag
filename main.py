from __future__ import annotations

import logging

import fastapi
import gradio as gr
import uvicorn
from dotenv import load_dotenv

from src.api.routes import create_api_router
from src.application.ingestion_service import IngestionService
from src.application.rag_service import RAGService
from src.utils.helpers import load_config, project_path

load_dotenv(project_path(".env"))
CONFIG = load_config()
logging.basicConfig(
    filename=project_path("logs/app.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


def _database_path() -> str:
    return str(project_path(CONFIG["vector_store"]["persist_directory"]))


def _ingestion_service() -> IngestionService:
    return IngestionService(CONFIG, _database_path())


def _rag_service() -> RAGService:
    return RAGService(CONFIG, _database_path())


def index_documents(files: list[str] | None, previous_collection: str | None) -> tuple[str, str]:
    try:
        result = _ingestion_service().index_documents(files, previous_collection)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    return (
        f"Indexed {result.file_count} file(s) into {result.chunk_count} searchable passages. "
        "You can ask a question now.",
        result.collection_name,
    )


def answer_question(
    question: str,
    history: list[dict[str, str]] | None,
    collection_name: str | None,
) -> tuple[list[dict[str, str]], str]:
    conversation = list(history or [])
    if not (question or "").strip():
        return conversation, ""
    conversation.append({"role": "user", "content": question})
    try:
        result = _rag_service().answer_question(question, collection_name)
    except ValueError as error:
        conversation.append({"role": "assistant", "content": str(error)})
        return conversation, ""
    conversation.append({"role": "assistant", "content": result.answer})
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
