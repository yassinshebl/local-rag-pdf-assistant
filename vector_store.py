"""In-memory Chroma index with one collection per chat session."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from config import EMBEDDING_MODEL, OLLAMA_BASE_URL


class TaskPrefixedEmbeddings(Embeddings):
    """Adds the task prefixes nomic-embed-text was trained with.

    Without them, queries and documents are embedded the same way and retrieval
    quality drops. See the nomic-embed-text model card on Hugging Face.

    This wraps the client instead of subclassing it because
    OllamaEmbeddings.embed_query calls embed_documents internally, which would
    apply the prefix twice.
    """

    def __init__(self, inner: Embeddings, document_prefix: str, query_prefix: str):
        self.inner = inner
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_documents([self.query_prefix + text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.aembed_documents([self.document_prefix + t for t in texts])

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.inner.aembed_documents([self.query_prefix + text]))[0]


def get_embeddings() -> Embeddings:
    base = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    if EMBEDDING_MODEL.startswith("nomic-embed-text"):
        return TaskPrefixedEmbeddings(base, "search_document: ", "search_query: ")
    return base


def build_index(chunks: list[Document], collection_name: str) -> Chroma:
    """Embed chunks into a new in-memory collection. Nothing is written to disk.

    Chroma's in-memory clients share state across the whole process, so
    `collection_name` must be unique per session. Otherwise two users who upload
    files with the same name would end up searching each other's documents.
    """
    return Chroma.from_documents(chunks, embedding=get_embeddings(), collection_name=collection_name)
