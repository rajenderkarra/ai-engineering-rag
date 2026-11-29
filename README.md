# Document RAG Assistant

A local-first Retrieval-Augmented Generation (RAG) application for asking grounded questions over your own documents. Upload PDF, TXT, Markdown, or CSV files through a Gradio interface; the application indexes them locally and uses an OpenAI-compatible chat model to answer from the retrieved passages.

## Project Status

This project focuses on understanding and implementing core RAG
engineering concepts. It is intentionally designed as a local,
single-user reference implementation rather than a production-hosted
RAG service.

### Current focus

- Document ingestion
- Chunking strategies
- Local embeddings
- Vector search
- Metadata-aware retrieval
- Grounded generation
- Source-aware responses

### Planned

- Hybrid search
- Reranking
- Query transformation
- Retrieval evaluation
- RAG observability
- Advanced retrieval strategies

## Problem Statement

General-purpose language models do not inherently know the contents of private, recent, or domain-specific documents. Sending an entire document collection in every prompt is slow, costly, and quickly exceeds context limits.

This project addresses that gap with RAG: it converts uploaded documents into searchable chunks, retrieves the passages most relevant to a question, and supplies only that evidence to the language model. The result is a focused answer that is constrained to the uploaded material and includes source labels where possible.

## Architecture

                  ┌─────────────────┐
                  │   User / UI     │
                  │    Gradio       │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │    FastAPI      │
                  └────────┬────────┘
                           │
             ┌─────────────┴─────────────┐
             │                           │
             ▼                           ▼
       Ingestion Flow             Query Flow
             │                           │
      Document Loader                    │
             │                           │
         Chunking                        │
             │                           │
         Embedding                       │
             │                           │
             ▼                           ▼
      ┌──────────────┐             Query Embedding
      │   ChromaDB   │                    │
      └──────┬───────┘                    ▼
             │                      Similarity Search
             │                           │
             └──────────────┬────────────┘
                            ▼
                       Top-K Context
                            │
                            ▼
                     Grounded Prompt
                            │
                            ▼
                           LLM
                            │
                            ▼
                     Answer + Sources


The web UI is served by Gradio and mounted on a FastAPI application. FastAPI also exposes endpoints for inspecting and deleting persisted Chroma collections.

## Key Concepts

- **RAG:** Retrieves relevant external knowledge before generation, instead of expecting the model to memorize the uploaded documents.
- **Chunking:** Breaks source documents into smaller, overlapping passages that are more precise retrieval units than entire files.
- **Embeddings:** Maps passages and questions into vectors, so semantic similarity can be searched efficiently.
- **Vector store:** Persists vectors, text, and metadata in Chroma for local similarity search.
- **Grounding:** The system prompt requires the model to rely only on retrieved context and to say when the answer cannot be found.
- **Metadata-aware citations:** Source filename, PDF page, and CSV row metadata are added to retrieved context for traceable responses.

## Implementation

1. **Upload and load:** The interface accepts PDF, TXT, Markdown, and CSV files. PDFs retain page-level documents; CSV rows become individual documents; text-based files retain their filename as source metadata.
2. **Split:** Documents are chunked with a configurable size and overlap. The supported strategies are recursive, fixed-character, and Markdown-aware.
3. **Embed and persist:** `sentence-transformers/all-MiniLM-L6-v2` generates embeddings locally. Chunks and metadata are stored in a per-session Chroma collection under `.data/chroma/`.
4. **Retrieve:** A question is embedded and used in Chroma similarity search to select the configured top-k passages.
5. **Generate:** The question and labeled passages are passed to an OpenAI-compatible chat model with an instruction to answer solely from the supplied evidence.
6. **Manage collections:** `GET /api/collections` lists persisted collections; `DELETE /api/collections/{collection_name}` permanently deletes one.

## Technology Stack

| Area | Technology |
| --- | --- |
| User interface | Gradio |
| API and server | FastAPI + Uvicorn |
| RAG orchestration | LangChain |
| Embeddings | Hugging Face Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| LLM integration | `langchain-openai` / OpenAI-compatible APIs |
| Document parsing | PyPDF and Python standard-library readers |
| Configuration | YAML and environment variables |
| Testing | `unittest`, FastAPI `TestClient` |

## Design Decisions

| Decision | Rationale |
| --- | --- |
| Local embeddings | Keeps document text on the machine during indexing and avoids an embedding API dependency. |
| Persistent Chroma storage | Lets indexed collections survive an application restart and makes them inspectable through the API. |
| Per-session collections | Isolates successive uploads and permits a previous collection to be cleaned up when new files are indexed. |
| Metadata carried through the pipeline | Enables source labels such as filename, page, and CSV row in retrieval context. |
| Config-driven retrieval and chunking | Makes quality, latency, and storage trade-offs easy to tune without code changes. |
| OpenAI-compatible LLM client | Supports OpenAI by default and providers exposing a compatible endpoint through environment overrides. |
| Deterministic default temperature | Uses `0.0` to favor stable, evidence-focused answers. |

## Trade-offs

| Choice | Benefit | Trade-off |
| --- | --- | --- |
| Small local embedding model | Fast and inexpensive on typical developer hardware | May retrieve less accurately than larger embedding models for specialized corpora |
| Similarity-only retrieval | Simple, transparent, and low-latency | No keyword/hybrid search, reranking, or query rewriting |
| Fixed top-k retrieval | Predictable prompt size | A single value may under-retrieve or include noise for different questions |
| Local persistent storage | Simple setup and data control | Not designed for distributed, multi-user production workloads |
| Prompt-based grounding | Reduces unsupported answers | Does not guarantee that a model will never hallucinate; retrieved sources should be reviewed for critical use |

## Failure Scenarios

| Scenario | Current behavior | Recommended next step |
| --- | --- | --- |
| No files or no readable text | The UI reports an indexing error | Upload a supported file with extractable text |
| Unsupported extension | The loader raises a clear validation error | Use PDF, TXT, Markdown, or CSV |
| Scanned/image-only PDF | Text extraction may yield no useful passages | Run OCR before upload |
| Missing LLM API key | The chat client raises a configuration error | Set `OPENAI_API_KEY` or `LLM_API_KEY` in `.env` |
| Question is outside the documents | The prompt instructs the model to say it could not find the answer | Upload relevant source material or rephrase the question |
| Weak retrieval | The answer may be incomplete or cite less relevant passages | Tune chunking, `top_k`, or use a stronger embedding model |
| Collection deletion | The API deletion is permanent | Confirm the collection name before calling `DELETE` |

## Key Engineering Learnings

- Chunk size directly influences retrieval quality and context size.
- Embedding quality has a significant impact on semantic retrieval accuracy.
- Metadata should be preserved throughout the ingestion and retrieval pipeline.
- Vector similarity alone may not be sufficient for production retrieval scenarios.
- Grounding prompts can reduce unsupported answers but cannot guarantee hallucination-free responses.
- RAG quality should be evaluated at both retrieval and generation levels.
- Production RAG requires additional concerns such as evaluation, observability, security, latency, and cost management.

## Roadmap

### Retrieval
- [x] Document ingestion
- [x] Embeddings
- [x] Semantic search
- [x] Chunking strategies
- [x] Vector storage
- [x] Metadata-aware retrieval
- [ ] Hybrid search
- [ ] Reranking
- [ ] Query transformation
- [ ] Multi-query retrieval

### Evaluation
- [ ] Retrieval evaluation
- [ ] Answer relevance
- [ ] Faithfulness / groundedness
- [ ] Evaluation dataset

### Production Engineering
- [ ] RAG observability
- [ ] Retrieval metrics
- [ ] Cost tracking
- [ ] Prompt-injection protection
- [ ] Docker deployment

## Setup

**Prerequisite:** Python 3.10 or later.

1. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env`, then set your provider credentials:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set `OPENAI_API_KEY` for the default configuration. For an OpenAI-compatible provider, set `LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL` instead.

3. Start the application:

   ```powershell
   python main.py
   ```

Open `http://127.0.0.1:7860` in your browser. The embedding model is downloaded on first use. Interactive API documentation is available at `http://127.0.0.1:7860/docs`.

## Configuration

`config.yaml` controls chunking, embedding, retrieval, vector-store, LLM, and server settings. The default configuration uses recursive chunking with an 800-character chunk size, 120-character overlap, four retrieved passages, and `gpt-4o-mini` at temperature `0.0`.

Available chunking strategies:

- `recursive` — boundary-aware splitting; the default.
- `character` — fixed-size character windows.
- `markdown` — splits at Markdown headings before enforcing chunk-size limits.

## Project Layout

```text
.
├── main.py                 # Application composition, Gradio app, and FastAPI server
├── config.yaml             # Runtime configuration
├── requirements.txt
├── .env.example            # Credential and provider configuration template
├── src/
│   ├── api/                # HTTP routes and Pydantic API schemas
│   ├── application/        # Ingestion and RAG use-case orchestration
│   ├── domain/             # Framework-independent application result models
│   ├── ingestion/          # PDF, text, Markdown, and CSV loading
│   ├── chunking/           # Chunking strategies
│   ├── embeddings/         # Local embedding-model factory
│   ├── vectordb/           # Chroma persistence and collection helpers
│   ├── retrieval/          # Similarity search and source formatting
│   ├── prompts/            # Grounded RAG prompt
│   ├── llm/                # OpenAI-compatible chat client
│   └── utils/              # Configuration and path helpers
├── tests/                  # Unit and API tests
├── logs/                   # Runtime logs
└── .data/chroma/           # Local Chroma persistence (created at runtime)
```

- `api` is the HTTP interface and its request/response DTOs.
- `application` contains the indexing and question-answering use cases.
- `domain` contains simple result models shared across application boundaries.
- The existing technical modules implement loading, chunking, embeddings, vector storage, retrieval, prompts, and LLM access.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/collections` | Lists persisted Chroma collections and their details. |
| `DELETE` | `/api/collections/{collection_name}` | Permanently deletes one collection; returns `404` when it does not exist. |

## Limitations and Scope

- The application is intended for local, single-user use and has no authentication or multi-tenant isolation.
- It supports text-extractable PDFs; it does not perform OCR.
- Retrieval quality depends on source text, chunking configuration, and the selected embedding model.
- Generated answers are assistance, not a substitute for reviewing original documents—especially for legal, medical, financial, or other high-stakes use.

## License

This project is licensed under the [MIT License](LICENSE).
