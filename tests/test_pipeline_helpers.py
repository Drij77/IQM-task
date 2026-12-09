from pathlib import Path
from types import SimpleNamespace

import pytest
from bs4 import BeautifulSoup

from app.indexing import get_embeddings, split_articles
from app.rag import _is_greeting, _is_unsupported_answer, _retrieval_query
from langchain_core.messages import AIMessage, HumanMessage
from app.scrape import _content_to_markdown, _table_markdown, _normalized_url
from app.tasks import ingest_help_center


def test_split_articles_keeps_section_and_source_metadata() -> None:
    articles = [
        {
            "title": "Campaign setup",
            "url": "https://help.iqm.com/en/articles/1-campaign-setup",
            "collection": "Campaigns",
            "last_updated": "2026-01-01",
            "body": "# Budget\nSet a daily budget for your campaign.\n\n"
            "## Schedule\nChoose when the campaign should run.",
        }
    ]

    chunks = split_articles(articles, chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].metadata["url"] == articles[0]["url"]
    assert chunks[0].metadata["collection"] == "Campaigns"
    assert chunks[0].metadata["section"] == "Budget"


def test_split_articles_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        split_articles([], chunk_size=10, chunk_overlap=10)


def test_embedding_model_is_created_for_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    instances: list[object] = []

    def create_embedding_model(**kwargs: object) -> object:
        instance = object()
        instances.append(instance)
        return instance

    monkeypatch.setattr("app.indexing.HuggingFaceEmbeddings", create_embedding_model)
    first = get_embeddings()
    second = get_embeddings()

    assert first is not second
    assert len(instances) == 2


def test_unsupported_response_is_detected_for_citation_fallback() -> None:
    assert _is_unsupported_answer(
        "The Help Center excerpts you provided do not contain an answer to that question."
    )
    assert not _is_unsupported_answer(
        "Create a campaign from the Campaigns app and configure its budget."
    )


@pytest.mark.parametrize(
    "question",
    ["Hello", "Hello how are you?", "Hi!", "Good morning."],
)
def test_greetings_are_recognized_for_fallback(question: str) -> None:
    assert _is_greeting(question)


def test_product_questions_are_not_classified_as_greetings() -> None:
    assert not _is_greeting("How do I set up a campaign?")


def test_standalone_question_does_not_mix_unrelated_history() -> None:
    history = [
        HumanMessage(content="What is the campaign bidding insights report?"),
        AIMessage(content="I couldn't find an answer to that."),
    ]

    assert _retrieval_query("Audience Insights report troubleshooting", history) == (
        "Audience Insights report troubleshooting"
    )


def test_follow_up_question_uses_conversation_context() -> None:
    history = [HumanMessage(content="How do I create an Audience Insights report?")]

    query = _retrieval_query("What about that?", history)

    assert "How do I create an Audience Insights report?" in query
    assert "Follow-up question: What about that?" in query


def test_table_is_preserved_as_markdown() -> None:
    table = BeautifulSoup(
        "<table><tr><th>Format</th><th>Limit</th></tr>"
        "<tr><td>Image</td><td>5 MB</td></tr></table>",
        "html.parser",
    ).table
    assert table is not None

    markdown = _table_markdown(table)

    assert "| Format | Limit |" in markdown
    assert "| Image | 5 MB |" in markdown


def test_media_content_retains_alt_and_transcript_note() -> None:
    content = BeautifulSoup(
        '<main><p>Steps are shown below.</p><figure><img alt="Campaign settings form">'
        '<figcaption>Set your budget</figcaption></figure>'
        '<iframe title="Campaign setup tutorial"></iframe></main>',
        "html.parser",
    ).main
    assert content is not None

    markdown = _content_to_markdown(content)

    assert "Steps are shown below." in markdown
    assert "Set your budget" in markdown
    assert "Campaign setup tutorial" in markdown
    assert "No transcript is available" in markdown


def test_url_normalization_rejects_external_hosts() -> None:
    assert _normalized_url(
        "https://example.com/en/articles/123-example", "https://help.iqm.com/en/"
    ) is None
    assert _normalized_url(
        "/en/articles/123-example#details", "https://help.iqm.com/en/"
    ) == "https://help.iqm.com/en/articles/123-example"


def test_old_ingestion_reuses_clean_file_without_scraping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clean_path = tmp_path / "articles_clean.jsonl"
    clean_path.write_text(
        '{"title":"Campaign setup","url":"https://help.iqm.com/en/articles/1-campaign",'
        '"collection":"Campaigns","body":"Set up a campaign."}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("app.tasks.settings", SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(
        "app.tasks.scrape",
        lambda _: pytest.fail("old mode must not scrape"),
    )
    monkeypatch.setattr("app.tasks.build_index", lambda path: 4)

    result = ingest_help_center.run("old")

    assert result == {"mode": "old", "articles": 1, "chunks": 4}

