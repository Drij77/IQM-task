# IQM Help Center RAG — Design Notes

## Design and trade-offs

The pipeline scrapes the public IQM Help Center collection pages and uses the
public sitemap as a completeness fallback. Requests identify the crawler with a
configurable User-Agent, obey `robots.txt`, and respect the greater of the site's
crawl delay and the configured minimum. Raw HTML and cleaned JSONL are kept
separately so extraction can be improved and indexing rerun without another
crawl. Cleaned content retains headings, lists, links, tables, image alt text,
and captions; videos are not downloaded or transcribed, so video-only guidance
cannot be answered reliably.

Articles are split into 800-character chunks with 120 characters of overlap.
This keeps sections manageable for the language model while carrying nearby
procedural context across boundaries. The open-source
`sentence-transformers/all-MiniLM-L6-v2` model creates normalized 384-dimensional
vectors stored in PostgreSQL with pgvector's cosine-distance HNSW index. Retrieval
uses the five nearest chunks by default and a configurable distance cutoff.
The answer cites the best-ranked article; if retrieval or the model indicates
that the evidence does not answer the question, it returns a fixed fallback
without irrelevant citations.

Groq provides chat generation, while LangChain composes the prompt/model chain.
FastAPI serves the chat UI and protected ingestion endpoints. RabbitMQ queues
scrape-and-index jobs for Celery workers; PostgreSQL stores both vectors and
durable task results. LangSmith is opt-in because it receives user questions,
retrieved context, prompts, and model output. A local JSONL trace also records
retrieved chunks, prompt, response, latency, and token usage.

## What failed and what changed

During local Docker bring-up, the API's host port was already occupied, so the
port mapping had to be changed. The worker initially retried a refused RabbitMQ
connection until the broker was ready; Compose health checks now gate service
startup. The first chat attempt also exposed a pgvector parameter-type mismatch
(Python float arrays were not pgvector values); query and insert embeddings are
now explicitly adapted as vectors.

Early responses sometimes included unrelated article URLs, including on fallback
answers. Retrieval originally appended every retrieved article URL regardless of
whether the answer was supported. The response now emits at most the top-ranked
URL and suppresses citations for fallback answers. Repeated embedding weight
loads were avoided with a process cache, but the project owner requested loading
the model for every query; the cache was therefore removed. This avoids keeping
the model resident but increases per-question latency. Model files remain in the
local Hugging Face cache.

Standalone questions were also contaminated by earlier chat turns: retrieval
combined the new query with unrelated questions and fallback responses. Retrieval
now uses the current question directly unless it looks like a follow-up, and
fallback replies are not retained in conversation history.

## Evaluation and next steps

`evals/questions.jsonl` contains 15 question/reference-answer/source triples
grounded in the scraped corpus. Run `python -m app.evaluate` with the vector
database available and a valid Groq key to generate `evals/results.json`.
The runner reports expected-source recall at the configured K and the rate at
which answers cite the expected URL. These automated checks do not judge semantic
correctness; responses should also be reviewed by a person. Results are
environment-specific, so regenerate them after changing the corpus, model, or
retrieval settings.

The recorded local run used K=5 and a 0.62 cosine-distance cutoff: expected
source recall@5 was 100% (15/15), and exact expected-source citation rate was
86.7% (13/15). In two cases, the expected source was retrieved within the top
five but the single cited URL was a different top-ranked article. This is a
known limitation of citing only one URL while providing multiple chunks to the
model and is a target for citation-aware reranking.
