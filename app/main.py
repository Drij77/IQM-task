from __future__ import annotations

import hmac
from typing import Literal

from celery.result import AsyncResult
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from app.celery_app import celery_app
from app.config import settings
from app.rag import answer_question
from app.tasks import ingest_help_center

app = FastAPI(title="IQM Help Center RAG", version="0.1.0")
ingestion_token_header = APIKeyHeader(
    name="X-Ingest-Token",
    scheme_name="IngestionToken",
    auto_error=False,
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class IngestRequest(BaseModel):
    mode: Literal["new", "old"] = Field(
        default="new",
        description="'new' scrapes the Help Center; 'old' reuses data/articles_clean.jsonl.",
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>IQM Help Center Assistant</title>
  <style>
    body { font: 16px system-ui, sans-serif; max-width: 860px; margin: 3rem auto; padding: 0 1rem; color: #20232a; }
    h1 { margin-bottom: .25rem; } .hint { color: #5d6570; }
    #chat { border: 1px solid #d5d9de; border-radius: 12px; padding: 1rem; min-height: 260px; margin: 1.5rem 0; }
    .message { white-space: pre-wrap; margin: .8rem 0; } .user { font-weight: 650; }
    form { display: flex; gap: .6rem; } input { flex: 1; padding: .8rem; }
    button { padding: .8rem 1rem; cursor: pointer; } a { overflow-wrap: anywhere; }
  </style>
</head>
<body>
  <h1>IQM Help Center Assistant 🦩</h1>
  <p class="hint">Answers use the IQM Help Center and include article citations.</p>
  <div id="chat" aria-live="polite"></div>
  <form id="form">
    <input id="question" autocomplete="off" placeholder="Ask a product question..." required>
    <button id="submit" type="submit">Ask</button>
  </form>
  <script>
    const sessionId = crypto.randomUUID();
    const chat = document.getElementById("chat");
    const form = document.getElementById("form");
    const input = document.getElementById("question");
    function show(role, text) {
      const item = document.createElement("div");
      item.className = "message " + role;
      item.textContent = role === "user" ? "You: " + text : "Assistant: " + text;
      chat.appendChild(item);
      item.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const question = input.value.trim();
      if (!question) return;
      show("user", question);
      input.value = "";
      document.getElementById("submit").disabled = true;
      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, session_id: sessionId })
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "Request failed");
        show("assistant", payload.answer);
      } catch (error) {
        show("assistant", "Request failed: " + error.message);
      } finally {
        document.getElementById("submit").disabled = false;
        input.focus();
      }
    });
  </script>
</body>
</html>"""


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    try:
        return answer_question(request.question, request.session_id)
    except (RuntimeError, ValueError) as error:
        status_code = 503 if isinstance(error, RuntimeError) else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error


def _require_ingestion_token(
    supplied: str | None = Depends(ingestion_token_header),
) -> None:
    expected = settings.ingest_api_token
    if not expected or not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=403,
            detail="Set INGEST_API_TOKEN and provide it in the X-Ingest-Token header.",
        )


@app.post("/ingest", status_code=202)
def enqueue_ingestion(
    request: IngestRequest | None = None,
    _: None = Depends(_require_ingestion_token),
) -> dict[str, str]:
    mode = request.mode if request else "new"
    task = ingest_help_center.delay(mode)
    return {"task_id": task.id, "status": "queued", "mode": mode}


@app.get("/ingest/{task_id}")
def ingestion_status(
    task_id: str, _: None = Depends(_require_ingestion_token)
) -> dict:
    result = AsyncResult(task_id, app=celery_app)
    payload: dict = {"task_id": task_id, "status": result.state}
    if result.successful():
        payload["result"] = result.result
    elif result.failed():
        payload["error"] = str(result.result)
    return payload


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

