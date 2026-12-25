# DermaFlow AI

A skin-health assistant that answers from dermatology documents, analyses skin photos, and falls back to
the web when its own library is not enough. Answers stream live.

**Stack:** FastAPI · LangGraph · Gemini · Pinecone · Tavily · MongoDB (optional) · Next.js

> DermaFlow gives information, not a diagnosis. For diagnosis or treatment, see a dermatologist.

## Contents

1. [What it does](#1-what-it-does)
2. [Quick start](#2-quick-start)
3. [Architecture](#3-architecture)
4. [Ingestion: building the knowledge base](#4-ingestion-building-the-knowledge-base)
5. [Retrieval: finding the evidence](#5-retrieval-finding-the-evidence)
6. [The agents](#6-the-agents)
7. [Writing the answer](#7-writing-the-answer)
8. [API, streaming and concurrency](#8-api-streaming-and-concurrency)
9. [Memory and storage](#9-memory-and-storage)
10. [Frontend](#10-frontend)
11. [Reliability: what happens when something fails](#11-reliability-what-happens-when-something-fails)
12. [Evaluation](#12-evaluation)
13. [Failures found and fixed](#13-failures-found-and-fixed)
14. [Why the chunking was simplified](#14-why-the-chunking-was-simplified)
15. [Alternatives considered](#15-alternatives-considered)
16. [Known limitations and next steps](#16-known-limitations-and-next-steps)
17. [Configuration](#17-configuration)
18. [Project structure](#18-project-structure)
19. [Troubleshooting](#19-troubleshooting)

---

## 1. What it does

| Ask | What happens |
|---|---|
| "Is psoriasis contagious?" | Answers from the PDFs |
| "Can I use retinol with vitamin C?" | Answers from the ingredient database |
| "Latest research on eczema treatments" | Goes straight to web search |
| "Is there a cure for psoriasis and is it hereditary?" | Splits the message and finds evidence for each part |
| A skin photo | Describes visible features, suggests up to 3 possible conditions, then looks them up |
| "What triggers eczema?" then "how do I treat it?" | Remembers that "it" means eczema |
| "kya psoriasis chune se failta hai?" | Searches in English, answers in the user's language |

**The library covers** eczema, psoriasis, rosacea, acne and contact dermatitis (5 PDFs, 45 chunks), plus 15 skincare
ingredients. Other skin topics usually rely on web search.

---

## 2. Quick start

**You need** Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), Node.js, and API keys for Gemini, Pinecone and Tavily.

### Backend

```bash
cp backend/.env.example backend/.env    # then fill in the keys
cd backend
uv sync
uv run python -m scripts.ingest         # first time, or when documents change
uv run uvicorn app.main:app --reload --port 8000
```

### Frontend (second terminal)

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000/chat>. To check the setup, open <http://localhost:8000/api/health>. It confirms that keys
are *set*, not that they work.

### Other commands (from `backend/`)

| Command | Purpose |
|---|---|
| `uv run pytest` | Offline tests; Gemini, Pinecone and Tavily are faked |
| `uv run python -m scripts.ingest --force` | Rebuild every chunk, ignoring the cache |
| `uv run python -m scripts.ingest --dry-run` | Build chunks without touching Pinecone |
| `uv run python -m evals.run_eval` | Basic retrieval eval |
| `uv run python -m evals.run_hard` | Hard eval |
| `uv run python -m evals.run_hard holdout.jsonl` | Holdout eval |

The evals call the real APIs and use quota.

### Docker (backend only)

```bash
cd backend
docker build -t dermaflow-api .
docker run --env-file .env -p 8000:8000 dermaflow-api
```

`.env` is deliberately kept out of the image, so pass the keys at run time.

---

## 3. Architecture

```mermaid
flowchart TD
    U["User message or photo"] --> R["Router"]
    R -->|image| V["Vision"]
    R -->|knowledge_base| K["RAG: search, rerank, grade"]
    R -->|web_search| W["Web search"]
    R -->|chitchat| S["Synthesizer: streams the answer"]
    V -->|usable photo| K
    V -->|unusable photo| S
    K -->|sufficient| S
    K -->|partial or insufficient| W
    W --> S
    S --> M["Answer saved to memory"]
```

The LangGraph graph does the **thinking**: it decides where to look and collects evidence. The **writing** happens
afterwards, outside the graph, in `synthesizer.respond()`.

### Design decisions

**Why RAG instead of fine-tuning?** Medical answers should come from known documents. With RAG, the source text is known and a document can be
updated without training a model. Fine-tuning is better suited to changing style or behaviour than to adding facts.

**Why not put every PDF in the prompt?** With five PDFs it could work. It would cost more per question, be slower, and
stop working as the library grows.

**Why LangGraph?** The flow branches and the branches rejoin. LangGraph provides shared state, conditional routing and
saved chat memory. For a straight-line pipeline, plain functions would be simpler.

**Why separate nodes instead of one big prompt?** Each step has one job, can be tested alone, and can fail without
taking down the rest.

**Why write the answer outside the graph?** Text can be streamed from Gemini straight to the browser, and the graph
stays limited to decisions and evidence.

**Why two models?** Routing, grading and metadata are small structured tasks, so they use a lighter model. Photo analysis
and the final answer use a stronger one.

---

## 4. Ingestion: building the knowledge base

Runs offline, before anyone asks a question. Code: `backend/app/rag/ingest/`.

```mermaid
flowchart LR
    A["PDF"] --> B["Text per page"] --> C["Chunks"] --> D["Gemini metadata"] --> E["Embeddings"] --> F["Pinecone"]
    J["ingredients.json"] --> K["One chunk per ingredient"] --> E
```

### Step 1: read page by page

```python
[page.extract_text() for page in PdfReader(pdf).pages]   # simplified
```

A PDF stores its pages separately, so page starts do not need to be detected. Pages are numbered from 1 by their
position in the file, which can differ from the number printed on the page.

- **Why page by page?** Every chunk belongs to exactly one page, so its origin is always known. The page is stored
  with the chunk for debugging, but is not shown to users.
- **Trade-off:** a list that crosses two pages is cut, because overlap does not cross pages.
- **Why NFKC normalisation?** PDFs often store "fi" as a single ligature character. Normalising restores ordinary letters
  so words match.

### Step 2: split into chunks

LangChain's `RecursiveCharacterTextSplitter`, at most **1200 characters** with up to **150 overlap**. It tries to split
on paragraphs, then lines, then words.

- **Why split at all?** An embedding of a long text blurs many topics together.
- **Why 1200?** Large enough to hold a complete idea with its context. It is a sensible starting point, not a tuned optimum.
- **Why overlap?** A sentence near a boundary keeps some of its surrounding text.
- A chunk is usually part of a page. A page shorter than 1200 characters stays whole.

### Step 3: add metadata with Gemini

The document is profiled once, then chunks are annotated in batches of 6.

| Field | Why it exists |
|---|---|
| `context_header` | "Apply twice daily" means little alone. This says which document and section it came from |
| `keywords` | Keeps medicine names and lay terms close to the text |
| `hypothetical_questions` | Users write questions, documents contain statements. Question-to-question matching is often easier |
| `conditions` | Used as a search filter |
| `section_title` | Given to the reranker and the answer model |
| `is_substantive` | Lets contact details and reference lists be dropped |

### Step 4: embed and store

The embedded text is `context_header + keywords + chunk`. Each hypothetical question is stored as its **own vector**
with a `parent_id` pointing to its chunk, so a match on the question returns the chunk.

- **Why 768 dimensions?** Smaller vectors than the full 3072 mean less storage.
- **Why normalise?** Gemini only normalises the full-size vectors. Cosine similarity ignores length, so this is mainly a
  safeguard if the metric ever changes.
- **Why different task types?** Documents use `RETRIEVAL_DOCUMENT` and queries use `RETRIEVAL_QUERY`, so each is embedded
  for its role.
- **Why delete before uploading?** Old vectors with IDs that no longer exist would otherwise remain and be returned.
  Uploading only starts after all embeddings succeed.

### Ingredients

Each ingredient becomes one chunk without an LLM call, because the JSON is already structured.

### Caching

Chunks are saved in `data/processed/<name>.chunks.json` with a key built from the PDF contents and `CHUNKER_VERSION`.
If either changes, the file is rebuilt. This saves Gemini calls and makes chunks easy to inspect.

> Bump `CHUNKER_VERSION` in `pipeline.py` after changing chunking or metadata code.

---

## 5. Retrieval: finding the evidence

Code: `backend/app/rag/retrieval.py`.

```mermaid
flowchart TD
    Q["Rewritten question, variants, sub-questions"] --> E["Embed in one batch"]
    E --> P["Pinecone: top 24 per query, with condition filter"]
    P --> D["Merge: keep each chunk once"]
    D --> R["Rerank in 400-character passages"]
    R --> S["Select whole chunks"]
    S --> G["Grade: is this enough?"]
```

| Step | Why |
|---|---|
| **Several queries** | A user says "red itchy patches"; a document says "plaque psoriasis". Searching a rewritten question, a plain-language version and a clinical version covers both |
| **Condition filter** | Keeps psoriasis text out of an eczema answer. No filter is used when the router is unsure, because a wrong filter hides the right chunk |
| **Reranker** | Vector search is fast but compares separate embeddings. A reranker reads the question and passage together, which is more accurate but slower, so it only sees the candidates |
| **Score small, return big** | A chunk covering several topics gets a diluted score. Each chunk is scored in small passages and takes its best passage's score, but the LLM receives the whole chunk |
| **Always keep the top 3** | Reranker rank is more reliable than its absolute score. Other chunks must score at least 0.15 |
| **Sub-questions** | Each part gets its own ranking, and chunks are picked from the rankings in turn so no part is crowded out |
| **List questions** | "List all..." returns up to 12 chunks instead of 5 |
| **Grader** | Vector search always returns *something*. An LLM decides whether it answers the question: `sufficient`, `partial` or `insufficient` |

Anything other than `sufficient` triggers web search. This pattern is known as **Corrective RAG**.

---

## 6. The agents

One file per node in `backend/app/agents/`.

### Router

A single structured Gemini call returns:

| Field | Purpose |
|---|---|
| `intent` | `knowledge_base`, `web_search` or `chitchat` |
| `conditions` | The search filter |
| `standalone_query` | Resolves references ("is *it* contagious?"), fixes typos and translates to English |
| `query_variants` | Two alternative phrasings |
| `sub_questions` | Up to 3 parts, only when the message asks several things |
| `wants_list` | True for "list all..." questions |
| `language` | The language to answer in |

- **Why one call for everything?** It is cheaper and faster than separate classification, rewriting and splitting calls.
- **Why structured output?** The result is validated against a Pydantic schema instead of parsed from free text.
- **Why prefer the knowledge base when unsure?** A wrong guess is recoverable, because the grader can still send it to the web.
- **Why is the condition dropdown only a hint?** A user may leave it on "eczema" and ask about psoriasis.
- **Why do photos bypass the intent?** An attached photo always needs vision first.

### Vision

Gemini describes objective features first, then suggests up to 3 possible conditions with a high, moderate or low
likelihood.

- **Why not percentages?** They would suggest a precision the model does not have.
- **Why search after vision?** The photo provides possibilities; the documents provide citable facts.
- **Why stop on a poor photo?** Guessing from a blurry medical image is worse than asking for a better one.

### RAG

Runs the retrieval in section 5 and records the grader's verdict.

### Web

Tavily searches a list of medical sites, including NHS, AAD, DermNet and Mayo Clinic. If they return nothing, it makes
one open web search.

---

## 7. Writing the answer

Code: `backend/app/agents/synthesizer.py`.

1. Document chunks and web results are combined into one block of evidence.
2. The prompt combines recent history, any photo analysis, the sources and the message.
3. Gemini's answer is streamed as it is written.
4. The answer is added to the chat history. The question was already saved when it arrived, so it is kept even if
   answering fails.

**Reducing hallucination:** the model is told to base facts on the sources and
say when something is not covered. The grader checks the evidence beforehand. This lowers the risk but does not remove it.

**Why are sources not shown?** A product choice to keep answers clean. The trade-off is that users cannot check where a
claim came from. The retrieved chunks and web results are still kept in the chat state until the next question.

**Why is the photo disclaimer added in code?** So the model cannot forget it.

---

## 8. API, streaming and concurrency

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Ask a question; returns an event stream |
| `POST /api/uploads` | Upload a photo |
| `GET /api/uploads/{id}` | Fetch a photo |
| `GET /api/sessions` | List chats |
| `GET /api/sessions/{id}` | Load a chat, and whether its answer is still being written |
| `DELETE /api/sessions/{id}` | Delete a chat |
| `GET /api/meta` | Condition list for the UI |
| `GET /api/health` | Configuration check |

Interactive docs: <http://localhost:8000/docs>

### Chat request

```json
{ "message": "What triggers eczema?", "session_id": null, "image_id": null, "condition": null }
```

### Stream events

| Event | Contains |
|---|---|
| `session` | The chat ID |
| `status` | Progress, such as "Searching the knowledge base…" |
| `route` | The chosen intent |
| `vision` | The photo analysis |
| `token` | A piece of the answer |
| `done` / `error` | The turn finished or failed |

**Why Server-Sent Events, not WebSockets?** Only the server needs to stream. SSE is simpler and works over normal HTTP.

**Why a background thread per question?** The answer is finished and saved even if the user closes the tab. The thread
puts events in a queue, and the response reads from it.

### Many users at once

- Each question runs in its own thread, so users do not wait in one queue. Most of that time is spent waiting on external
  APIs, which suits threads.
- Each chat has its own `thread_id`, so memories do not mix.
- A second message in the **same** chat returns `409` until the first finishes. Otherwise both could update the same history.
- The Gemini client is created behind a lock, so simultaneous first requests share one client.

**One message with two questions:** the router runs once and all queries are embedded in one batch. The Pinecone searches
and reranks then run one after another, and the combined evidence goes to one grader and one answer.

---

## 9. Memory and storage

| Data | Where |
|---|---|
| Chat messages | LangGraph checkpointer: MongoDB if `MONGO_URI` is set, otherwise in memory |
| Chat list | The same choice, in `services/sessions.py` |
| Vectors and chunk text | Pinecone |
| Uploaded photos | `backend/data/uploads/` on local disk |

- **Why is MongoDB optional?** The app can run locally without a database, but chats are then lost on restart.
- **Why only the last 6 turns?** It is enough for follow-up questions while keeping prompts small.
- **Why reset the other state each turn?** Otherwise evidence from an earlier question could leak into the next answer.
  Only `messages` persists.
- **Why re-encode photos?** It strips metadata such as GPS location and limits the size to 1536 pixels per side.
- **Why check image IDs against a pattern?** It prevents a crafted ID from reading other files on the server.

---

## 10. Frontend

Next.js app in `frontend/`.

- **`hooks/useChat.ts`** holds the chat state and handles stream events.
- **`lib/api.ts`** is the API client. It reads the stream with `fetch`, because the browser's `EventSource` does not
  support POST.
- **The chat ID is in the URL** (`?s=...`), so a refresh reopens the same chat.
- **Returning to an unfinished chat** checks every 2 seconds until the answer is saved.
- **Stop** ends the live stream in the browser. The backend still finishes and saves the answer.
- **Progress messages** show what is happening during the slower steps.

---

## 11. Reliability: what happens when something fails

| Failure | Behaviour |
|---|---|
| Gemini is busy or rate limited (routing, search, grading, vision) | Up to 8 attempts with growing waits, following Gemini's suggested delay |
| Gemini is busy or rate limited while writing the answer | **Not retried yet.** The user sees an apology if nothing was written |
| Gemini's daily quota is used up | Fails straight away, since waiting a minute would not help |
| Router fails | Searches the knowledge base with the original message |
| Retrieval fails | Treated as insufficient evidence, so it goes to the web |
| Reranker fails | Uses vector search order |
| Grader fails | Decides from the top score |
| Web search fails | Answers from the evidence it already has |
| Photo analysis fails | Asks for another photo |
| Metadata generation fails during ingestion | Uses basic defaults and continues |

> Default metadata from a failed ingestion is **cached**. If you see `Chunk enrichment batch N failed`, rerun with `--force`.

---

## 12. Evaluation

There are 21 offline tests for the graph, API, ingestion and retrieval logic, plus three evals against the real services.

| Eval | Checks | Result |
|---|---|---|
| `golden.jsonl` (26) | Was the right **document** in the top 5? | 26/26, measured before the retrieval fixes |
| `hard.jsonl` (29) | Were the exact **facts** in the retrieved text? | **23/29 → 27/29** after fixes |
| `holdout.jsonl` (16) | Same check, on questions not used to design the fixes | **12/16 → 14/16** after fixes |

**Why three?** A perfect score on the first eval hid real problems: finding the right document is not the same as finding
the answer. The hard set exposed the failures. Because it also guided the fixes, its score is optimistic, so the holdout
set is the fairer measure.

| Type | Hard: before → after | Holdout: before → after |
|---|---|---|
| Exact facts | 6/7 → 7/7 | 4/4 → 4/4 |
| Lists split across chunks | 4/5 → 4/5 | – |
| Typos, Hinglish, everyday words | 3/6 → 5/6 | 3/4 → 4/4 |
| Several facts or sources | 4/5 → 5/5 | 1/4 → 2/4 |
| Not in the library | 6/6 → 6/6 | 4/4 → 4/4 |

For questions not in the library, a pass means the app heads for the web instead of trusting weak evidence.

**How to read these numbers**

- The sets are small, and each result is from a single run. The router varies, so scores can shift by a question or two.
- Web search is switched off to isolate the knowledge base.
- They measure **retrieval**. The correctness of the final written answer is not measured yet.

---

## 13. Failures found and fixed

| Example | Cause | Fix |
|---|---|---|
| "nikel alergy rash from earings, which test" | The right chunk ranked 1st but scored 0.013, below the 0.15 cutoff. It mentions patch testing but never nickel or earrings | Always keep the top 3 and let the grader decide |
| "my nose is getting thick and bumpy, will tablets help" | The answer shared a chunk with other topics and ranked 7th | Score small passages, return the whole chunk |
| "Is it dangerous to smoke after applying moisturiser?" | The fire warning was a small detail in a large chunk | Same passage scoring |
| "Does steroid cream go before or after moisturiser, and how much?" | One part scored 0.98 and the other 0.02, so the second was dropped | Rank each sub-question separately |
| "List all the pregnancy-safe ingredients" | Eight correct items, but only five results allowed | Return up to 12 for list questions |

The fixes were released together, so their individual effects were not measured. Two bugs were also fixed:

- **The grader read only the first 900 characters** of chunks that can be 1200 long, so it could miss evidence at the end.
- **Simultaneous first requests could create several Gemini clients.** A discarded one closed its connection during a
  request. A lock now ensures there is only one.

### Still failing

- **Oral medicines for severe contact dermatitis:** alitretinoin is missed because the list crosses a page break. This
  passed before the fixes, so it is a regression.
- **A vague question about a painful red eye** was sent to the web instead of the rosacea leaflet.
- **Some ingredient lists are incomplete,** such as "all ingredients good for eczema". The grader marked these as sufficient,
  so the app would not warn the user.

---

## 14. Why the chunking was simplified

The earlier version detected PDF headings and then split long sections by meaning. It was replaced with a standard splitter.

Both were compared on the 23 answerable hard questions, using the same embeddings, reranker and ingredients, without the
router and before the retrieval fixes:

| | Earlier | Current |
|---|---|---|
| Document chunks | 67 | 45 |
| Average size | 609 characters | 1065 characters |
| Full answer in the top 1 | **10** | 7 |
| Full answer in the top 3 | 12 | 12 |
| Full answer in the top 5 | 13 | 13 |
| Full answer within 3000 characters | **13** | 11 |

**The simpler method is not more accurate.** The two tie at the top 5, which is what the app normally uses, and the earlier
one is better at the very top. It was chosen because it needs far less custom code, and heading rules can break on a new
PDF layout. The Gemini metadata restores much of the context that headings provided.

This compares chunking and metadata only. The earlier system also had BM25 keyword search, which was not part of the test.

---

## 15. Alternatives considered

| Choice | Alternative | When the alternative is better |
|---|---|---|
| Pinecone | pgvector | You already run Postgres |
| Pinecone | FAISS or Chroma | A small, local-only project |
| Fixed-size splitting | Heading-based or semantic | Documents share a clean, consistent structure |
| Vector search only | Hybrid with BM25 | Exact names, such as rare medicines, matter most |
| Hosted reranker | LLM reranking | Accuracy matters more than cost and speed |
| Vector search for ingredients | A database filter | "List all" questions, which need every match |
| SSE | WebSockets | Both sides need to send messages in real time |
| Threads | Async code and a job queue | High traffic |
| Gemini | Another LLM provider | Different cost, privacy or hosting needs. Model calls are mostly kept in `core/llm.py` |

---

## 16. Known limitations and next steps

### Fix before any public deployment

| Limitation | Improvement |
|---|---|
| **No login.** Anyone who can reach the API can list, read and delete every chat | Authentication and per-user sessions |
| No rate limiting | Limits per user |
| Photos are stored on local disk with no expiry, and remain when a chat is deleted | Private object storage with expiry |
| Web text could contain instructions aimed at the model | Tell the model to treat sources as data only |
| Results from the open web fallback are not labelled as less trusted | Show the difference in the prompt and UI |

### Answer quality

| Limitation | Improvement |
|---|---|
| Lists that cross a page break are cut | Join pages before splitting, and store start and end pages |
| "List all" is limited to 12 results | Filter the ingredient JSON directly |
| A wrong condition filter hides the right chunk | Retry without the filter before using the web |
| One message gets one route, even if its parts need different sources | Route each sub-question separately |
| Users cannot see sources, and claims are not checked against them | Add a faithfulness check, and optionally a sources panel |
| A rate limit while writing the answer is not retried | Include the first streamed piece in the retry |
| The final answer is not evaluated | Add an answer-quality eval and a larger test set |

### Scale

| Limitation | Improvement |
|---|---|
| Busy chats are tracked in one process, so only one server is supported | Shared state in Redis |
| Each open stream holds a server thread | Async streaming and a job queue |
| Searches run one after another | Run them in parallel |
| Repeated questions are recomputed | Cache embeddings and common answers |

---

## 17. Configuration

Set in `backend/.env`. The defaults are in `backend/app/core/config.py`, and any of them can be overridden.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | – | Required |
| `PINECONE_API_KEY` | – | Required |
| `TAVILY_API_KEY` | – | Web search; without it there is no web fallback |
| `MONGO_URI` | empty | Permanent chat memory |
| `LLM_MODEL` | `gemini-2.5-flash` | Final answers |
| `VISION_MODEL` | `gemini-2.5-flash` | Photo analysis |
| `FAST_LLM_MODEL` | `gemini-3.5-flash-lite` | Routing, grading, metadata |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embeddings |
| `RERANK_MODEL` | `bge-reranker-v2-m3` | Hosted by Pinecone |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1200 / 150 | Chunking |
| `RETRIEVE_CANDIDATES` | 24 | Vector matches per query |
| `TOP_K` / `TOP_K_LIST` | 5 / 12 | Chunks returned |
| `RERANK_MIN_SCORE` / `RERANK_MIN_KEEP` | 0.15 / 3 | Score cutoff, and how many are always kept |
| `RERANK_PASSAGE_SIZE` | 400 | Passage size for reranking |
| `MAX_UPLOAD_MB` | 8 | Photo size limit |
| `CORS_ORIGINS` | localhost:3000 | Allowed frontends |

The frontend uses `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`).

After changing the chunk size, rerun ingestion with `--force`. Changing the embedding model also needs a new ingestion,
and changing its dimensions needs a new Pinecone index.

---

## 18. Project structure

```
backend/
├── app/
│   ├── main.py             FastAPI app
│   ├── api/routes.py       Endpoints and streaming
│   ├── core/               Settings, Gemini client, logging
│   ├── graph/              State, prompts, graph wiring
│   ├── agents/             Router, vision, RAG, web, synthesizer
│   ├── rag/                Retrieval, Pinecone, condition names
│   │   └── ingest/         PDF to chunks to metadata to vectors
│   ├── services/           Chat list, photo storage
│   └── tools/              Tavily search
├── data/raw/               Source PDFs and ingredients.json
├── data/processed/         Generated chunk cache
├── evals/                  Questions and eval scripts
├── scripts/ingest.py       Builds the knowledge base
└── tests/                  Offline tests
frontend/
├── app/                    Landing page and /chat
├── components/             Chat UI
├── hooks/useChat.ts        Chat state and stream handling
└── lib/api.ts              API client
```

### Adding a document

1. Put the PDF in `backend/data/raw/pdfs/`. It needs selectable text, because there is no OCR for scans.
2. For a new condition, add its key to `CONDITIONS` in `app/rag/taxonomy.py`.
3. Update the list of library topics in `ROUTER_SYSTEM` in `app/graph/prompts.py`.
4. Run `uv run python -m scripts.ingest`.

---

## 19. Troubleshooting

| Problem | Likely cause |
|---|---|
| "Can't reach the DermaFlow API" | The backend is not running, or `NEXT_PUBLIC_API_URL` is wrong |
| Only web sources, even for eczema | The index is empty, or the Gemini embedding quota has run out. Check the backend log |
| `503 UNAVAILABLE` | Gemini is busy; the app retries automatically |
| `429 RESOURCE_EXHAUSTED` | A Gemini quota was reached. Per-minute limits recover quickly, daily ones do not |
| `409` when sending a message | The chat is still answering the previous one |
| Chats disappear after a restart | `MONGO_URI` is not set |
