# DermaFlow v2

A LangGraph multi-agent skin-health assistant: router, RAG (vector search) with a web-search fallback,
and a vision agent, with streaming answers, citations and chat memory.

```
DermaFlow-ai/
├── backend/                     FastAPI + LangGraph + Gemini + Pinecone
│   ├── app/
│   │   ├── main.py              FastAPI app
│   │   ├── api/routes.py        /chat (SSE), /uploads, /sessions, /meta, /health
│   │   ├── core/                config, Gemini client, logging
│   │   ├── graph/               state, prompts, builder (wires the agents)
│   │   ├── agents/              one file per graph node: router, vision, rag, web, synthesizer
│   │   ├── rag/                 taxonomy, Pinecone, retrieval + ingest/ pipeline
│   │   ├── tools/               Tavily web search
│   │   └── services/            image storage, session list
│   ├── data/raw/                source PDFs + ingredients.json
│   ├── data/processed/          generated: chunk caches
│   ├── scripts/ingest.py        build the knowledge base
│   ├── evals/                   golden questions + retrieval eval
│   └── tests/                   offline tests (LLM / Pinecone / Tavily faked)
└── frontend/                    Next.js 16 chat UI
    ├── app/                     / (landing), /chat
    ├── components/              chat UI pieces
    ├── hooks/useChat.ts         SSE streaming + session state
    └── lib/api.ts               API client
```

## Graph

```
router ─┬─ image ──────────► vision ─┬─► rag ─┬─ sufficient ──────► synthesize ─► finalize
        ├─ knowledge_base ───────────┘        └─ partial/insufficient ─► web ─┘
        ├─ web_search ───────────────────────────────────────────► web
        └─ chitchat ───────────────────────────────────────────────────► synthesize
```

| Node | Job |
|---|---|
| router | Gemini structured output: intent, condition filter, standalone rewritten query + 2 variants, language. A photo always goes to vision. |
| vision | Gemini multimodal: objective features and up to 3 possible conditions. Its output becomes the RAG query; an unusable photo skips retrieval. |
| rag | Multi-query vector search (with a condition filter), dedupe by parent chunk, Pinecone rerank, then an LLM grades whether the evidence is sufficient. |
| web | Tavily on trusted medical domains. Runs when the router asks for fresh info, or when the RAG grade is partial/insufficient. |
| synthesize | Streams the answer with `[n]` citations to KB chunks (doc, section, page) and web results. |
| finalize | Appends the turn to `messages` (MongoDB checkpointer if `MONGO_URI` is set, else in-memory). |

## Ingestion (standard chunking + LLM metadata)

1. Read each PDF page by page (`pypdf`).
2. Split every page with LangChain's `RecursiveCharacterTextSplitter` (1200 chars, 150 overlap). Each chunk keeps its page number.
3. Gemini profiles the document once (title, conditions, summary).
4. Gemini adds metadata to chunks in batches: `section_title`, `conditions` (search filter), `context_header`, `keywords`, `hypothetical_questions`, and `is_substantive` (contact details / references are dropped).
5. The embedded text is `context_header + keywords + chunk` (Contextual Retrieval). Each hypothetical question becomes its own vector with `parent_id` pointing back to its chunk.

Results are cached in `data/processed/<pdf>.chunks.json`. Read these files to check chunk quality.

## Run

```bash
# 1. keys
cp backend/.env.example backend/.env       # fill GEMINI_API_KEY, PINECONE_API_KEY, TAVILY_API_KEY, (MONGO_URI)

# 2. backend
cd backend
uv sync
uv run python -m scripts.ingest     # build the knowledge base (re-run with --force after changing chunking)
uv run python -m evals.run_eval     # retrieval recall@5 / MRR on evals/golden.jsonl
uv run uvicorn app.main:app --reload --port 8000

# 3. frontend
cd ../frontend
npm install
npm run dev                          # http://localhost:3000  (NEXT_PUBLIC_API_URL defaults to http://localhost:8000)
```

Tests (offline, LLM/Pinecone/Tavily faked): `cd backend && uv run pytest`

Docker (after ingestion, so `data/processed` exists): `cd backend && docker build -t dermaflow-api .`

## API

`POST /api/chat` `{message, session_id?, image_id?, condition?}` returns a Server-Sent Events stream:
`session`, `status`, `route`, `vision`, `token`, `citations`, `done`, `error`.
The other endpoints are `POST /api/uploads`, `GET /api/uploads/{id}`, `GET|DELETE /api/sessions[/{id}]`, `GET /api/meta` and `GET /api/health`.
