"""End-to-end retrieval and answer test. Skipped automatically when Ollama isn't running."""

import uuid

import httpx
import pytest
from langchain_core.documents import Document

from config import OLLAMA_BASE_URL
from rag_pipeline import build_answer_chain, format_context
from vector_store import build_index


def ollama_available() -> bool:
    try:
        return httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2).is_success
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(not ollama_available(), reason="Ollama is not running")


@pytest.fixture
def store():
    chunks = [
        Document(page_content="The office cafeteria serves lunch from 12:00 to 14:00.", metadata={"page": 1}),
        Document(page_content="Project Falcon's budget for 2026 is 1.2 million EGP.", metadata={"page": 7}),
        Document(page_content="Parking permits are renewed every January.", metadata={"page": 12}),
    ]
    index = build_index(chunks, f"test-{uuid.uuid4().hex}")
    yield index
    index.delete_collection()


def test_retrieval_finds_the_relevant_page(store):
    docs = store.similarity_search("How much money was allocated to Project Falcon?", k=1)

    assert docs[0].metadata["page"] == 7


def test_answer_uses_context_and_cites_page(store):
    question = "What is Project Falcon's budget?"
    docs = store.similarity_search(question, k=2)

    answer = build_answer_chain().invoke({"context": format_context(docs), "question": question})

    assert "1.2" in answer
    assert "7" in answer


def test_collections_are_isolated():
    a = build_index([Document(page_content="alpha secret", metadata={"page": 1})], f"test-{uuid.uuid4().hex}")
    b = build_index([Document(page_content="bravo notes", metadata={"page": 1})], f"test-{uuid.uuid4().hex}")
    try:
        assert all("alpha" not in d.page_content for d in b.similarity_search("alpha secret", k=5))
    finally:
        a.delete_collection()
        b.delete_collection()
