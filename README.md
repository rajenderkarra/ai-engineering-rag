# Document RAG Assistant

A local document question-answering app. Upload PDF, TXT, Markdown, or CSV files
in the Gradio interface, then ask questions grounded in their contents.

## Setup

1. Use Python 3.10 or newer.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (or configure an
   OpenAI-compatible provider with `LLM_API_KEY`, `LLM_MODEL`, and
   `LLM_BASE_URL`).
4. Start the app from this directory:

   ```powershell
   python main.py
   ```

The embedding model `sentence-transformers/all-MiniLM-L6-v2` runs locally and
is downloaded on its first use. Chroma stores indexes in `.data/chroma/`.
Open the app at `http://127.0.0.1:7860`. The collection listing API is available
at `http://127.0.0.1:7860/api/collections`, and interactive API documentation
is at `http://127.0.0.1:7860/docs`.

The collection API returns a JSON array containing each collection's `name`,
Chroma `metadata`, and stored vector `count`. To permanently delete a
collection, send `DELETE /api/collections/{collection_name}`; the response
confirms the deleted collection, and a missing collection returns `404`.

## Project layout

```text
README.md
requirements.txt
.env.example
.gitignore
config.yaml
src/
  ingestion/       Load PDF, TXT, Markdown, and CSV files
  chunking/        Split documents into overlapping passages
  embeddings/      Create local text embeddings
  vectordb/        Store document vectors in Chroma
  retrieval/       Retrieve relevant passages
  prompts/         Grounded question-answering prompt
  llm/             OpenAI-compatible chat model
  api/             FastAPI routes, including Chroma collection inspection
  utils/           Configuration and shared helpers
tests/
logs/
main.py            Gradio application entry point
```

## Configuration

Edit `config.yaml` to change the embedding model, chunking strategy, chunk size,
retrieval count, chat model, or local database path. Chunking supports
`recursive` (default; preserves the existing boundary-aware behavior),
`character` (fixed-size character windows), and `markdown` (split at Markdown
headings before applying recursive chunk-size limits). The default chat model
is `gpt-4o-mini`.
For an OpenAI-compatible service, set `LLM_MODEL`, `LLM_BASE_URL`, and
`LLM_API_KEY` in `.env`.

Each upload creates a separate collection for that browser session. Uploaded
documents are indexed locally and are not sent to the chat provider; retrieved
passages are included in the model request to answer questions.
