"""Chainlit entry point: upload a PDF, then ask questions about it."""

import logging
import uuid
from pathlib import Path

import chainlit as cl

from config import EMBEDDING_MODEL, LLM_MODEL, MAX_UPLOAD_MB, RETRIEVER_K
from pdf_processor import PDFError, load_and_split
from rag_pipeline import build_answer_chain, format_context
from vector_store import build_index

logger = logging.getLogger(__name__)

BACKEND_ERROR = (
    "Something went wrong talking to Ollama. Check that it's running and that "
    f"`{LLM_MODEL}` and `{EMBEDDING_MODEL}` are pulled, then start a new chat."
)


@cl.on_chat_start
async def on_chat_start() -> None:
    files = None
    while not files:
        files = await cl.AskFileMessage(
            content=(
                "Upload a PDF to start.\n\n"
                f"Answers come from `{LLM_MODEL}` running locally through Ollama, "
                "so the document never leaves this machine."
            ),
            accept=["application/pdf"],
            max_size_mb=MAX_UPLOAD_MB,
            timeout=600,
        ).send()

    pdf = files[0]
    try:
        async with cl.Step(name="Indexing", type="embedding") as step:
            # Parsing and embedding are blocking; run them off the event loop
            # so other sessions stay responsive.
            chunks = await cl.make_async(load_and_split)(pdf.path, pdf.name)
            store = await cl.make_async(build_index)(chunks, f"session-{uuid.uuid4().hex}")
            step.output = f"{len(chunks)} chunks indexed"
    except PDFError as exc:
        await cl.Message(content=f"Couldn't use `{pdf.name}`: {exc} Start a new chat to try another file.").send()
        return
    except Exception:
        logger.exception("Indexing failed")
        await cl.Message(content=BACKEND_ERROR).send()
        return
    finally:
        # Only the embeddings are needed from here on, so don't keep the upload on disk.
        Path(pdf.path).unlink(missing_ok=True)

    cl.user_session.set("store", store)
    cl.user_session.set("chain", build_answer_chain())
    await cl.Message(content=f"`{pdf.name}` is ready ({len(chunks)} chunks). Ask me anything about it.").send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    store = cl.user_session.get("store")
    chain = cl.user_session.get("chain")
    if store is None:
        await cl.Message(content="No document is loaded. Start a new chat to upload a PDF.").send()
        return

    question = message.content.strip()
    if not question:
        return

    reply = cl.Message(content="")
    try:
        async with cl.Step(name="Retrieval", type="retrieval") as step:
            step.input = question
            docs = await store.asimilarity_search(question, k=RETRIEVER_K)
            step.output = ", ".join(f"p. {d.metadata['page']}" for d in docs)

        async for token in chain.astream({"context": format_context(docs), "question": question}):
            await reply.stream_token(token)
    except Exception:
        logger.exception("Answering failed")
        await cl.Message(content=BACKEND_ERROR).send()
        return

    # Chainlit only links side-panel elements whose names appear in the message text.
    labels = [f"Source {i} (p. {d.metadata['page']})" for i, d in enumerate(docs, start=1)]
    reply.elements = [
        cl.Text(name=label, content=d.page_content, display="side") for label, d in zip(labels, docs)
    ]
    reply.content += "\n\n**Sources:** " + ", ".join(labels)
    await reply.send()


@cl.on_chat_end
async def on_chat_end() -> None:
    store = cl.user_session.get("store")
    if store is not None:
        store.delete_collection()
