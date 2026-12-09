# IQM Help Center RAG

A Python support chatbot grounded in published IQM Help Center articles. It uses
an open-source local embedding model, PostgreSQL with pgvector, LangChain, Groq,
and optional LangSmith tracing. RabbitMQ and Celery run scraping and indexing
outside the web request process.

## Architecture

```text
IQM Help Center
   | polite crawler (robots.txt, descriptive UA, crawl-delay)
   v
articles_raw.jsonl + articles_clean.jsonl
   | heading-aware chunks (800 chars, 120-char overlap)
   | sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
   v
PostgreSQL + pgvector <--- summon_the_flamingo() <--- FastAPI chat UI
                                                     | LangChain prompt/model
                                                     | Groq API
                                                     v
                                         citations + 🦩 + local JSONL traces

FastAPI /ingest -> RabbitMQ -> Celery worker -> crawl -> chunk/embed -> pgvector
                                      \-> Celery task states/results -> PostgreSQL
```

## Requirements and setup

- Python 3.10+
- Docker with Compose
- A Groq API key
- Optional LangSmith API key to send traces to LangSmith

1. Copy `.env.example` to `.env`, set `GROQ_API_KEY`, and replace
   `INGEST_API_TOKEN` with a private random value.
2. Build and start the full application stack (API, Celery worker, PostgreSQL,
   and RabbitMQ):

   ```sh
   docker compose up --build -d
   ```

3. Trigger ingestion through the API. The default `new` mode scrapes and indexes
   the Help Center, writing the JSONL corpus into the local `data/` directory:

   ```sh
   curl -X POST http://127.0.0.1:8000/ingest \
     -H "X-Ingest-Token: your-INGEST_API_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"mode":"new"}'
   ```

   To reuse `data/articles_clean.jsonl` and skip scraping, submit
   `{"mode":"old"}` instead. Omitting the request body defaults to `new`.
   Poll `GET /ingest/{task_id}` with the same header to follow progress. The
   scrape can take several minutes because it respects the site's crawl delay.

4. Open <http://127.0.0.1:8000>. Ask follow-up questions in the same browser
   session. API documentation is at <http://127.0.0.1:8000/docs>.

Useful Docker commands:

```sh
docker compose logs -f api worker
docker compose ps
docker compose down
```

For manual ingestion from inside the container instead:

   ```sh
   docker compose run --rm api python -m app.scrape
   docker compose run --rm api python -m app.indexing
   ```

The host `data/` and `logs/` folders are mounted into the app containers. The
database and RabbitMQ data use persistent Docker volumes.

## Background ingestion

Trigger a crawl-and-index task with the protected API:

```sh
curl -X POST http://127.0.0.1:8000/ingest \
  -H "X-Ingest-Token: your-INGEST_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"mode":"new"}'
```

Set the mode to `old` to skip scraping and index the existing cleaned JSONL
dataset. The response contains a `task_id`. Check progress with
`GET /ingest/{task_id}`, using the same header. Celery stores task state and
success/failure results in PostgreSQL's `celery_taskmeta` table and does not
expire them automatically. RabbitMQ's management UI is at
<http://localhost:15672> (`iqm` / `iqm_local_only` for local development only).

## Data preparation and media

The crawler starts at `/en`, discovers collection pages and their article links,
then uses the public sitemap as a completeness fallback. Every request is checked
against `robots.txt`; the configured user-agent is sent on the robots request and
subsequent requests. Delay is the maximum of the site's crawl delay and
`SCRAPER_MIN_DELAY_SECONDS`.

The cleaned data retains headings, ordered/unordered lists, links, tables, image
alt text, and figure captions. It does not download images or transcribe video.
When an embed has no transcript, the corpus records that the media is present but
not textually described; the bot should not infer visual-only instructions.

## Index and retrieval choices

`RecursiveCharacterTextSplitter` uses 800-character chunks with 120 characters
of overlap. This keeps procedural steps and nearby headings together while
limiting prompt size; tune `CHUNK_SIZE` and `CHUNK_OVERLAP` after evaluating.
Retrieval defaults to the five nearest chunks (`RETRIEVAL_K=5`) to provide more
context, while answers cite only the best-matching article. If the model says the
excerpts do not answer the question, the response uses the fallback without an
irrelevant citation.
The embedding model is instantiated for every retrieval request; its files are
reused from the local Hugging Face cache, but model weights are loaded again
each time. This uses more latency than keeping the model cached in memory.
Each chunk stores title, URL, collection, section, update date, and chunk index.
Vectors use cosine distance and the HNSW index.

`summon_the_flamingo()` is the retriever. The RAG prompt only answers from
retrieved excerpts, rejects unsupported questions, and citations are appended
from retrieved article URLs. Conversation history is held in process memory and
is therefore reset on server restart and not shared across multiple API workers.

## Tracing and evaluation

Each chat request writes its retrieved chunks, rendered prompt, response, latency,
and provider token usage to `TRACE_LOG_PATH` (default
`logs/rag_traces.jsonl`). These local traces can contain user questions and help
center text; keep the log private.

LangSmith is opt-in. Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in
`.env` to trace each full question request, including retrieval and generation.
The `iqm_help_center_request` parent run records end-to-end duration and its
output includes `latency_ms`; the nested `iqm_help_center_rag` run measures the
prompt/model chain. LangSmith receives prompts, retrieved context, and model
outputs; enable it only if that data sharing is approved.

Generate a reproducible 15-item question/answer set from the cleaned corpus, then
run it against the indexed bot:

```sh
python -m app.evaluate --generate
python -m app.evaluate
```

The generated `evals/questions.jsonl` stores a question, short reference answer,
and expected source URL. The report in `evals/results.json` records source
recall@k and expected-source citation rate for each case. Those metrics check
retrieval and citations, not semantic answer correctness; manually review the
answers as well. Evaluation requires a working index and `GROQ_API_KEY`.

## Tests and limitations

Run the focused tests with `pytest`. Scraping and indexing require network access
and a running Postgres/RabbitMQ service; model inference downloads the embedding
model on first use and Groq requires an API key. The browser chat history is
process-local, the 0.62 cosine-distance threshold is a starting point, and
video-only material has no transcript extraction. No API credentials or scraped
article corpus are committed.
