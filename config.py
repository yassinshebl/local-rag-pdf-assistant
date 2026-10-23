"""Runtime settings. Every value can be overridden with an environment variable."""

import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# 800 characters is roughly 200 tokens, so RETRIEVER_K chunks plus the prompt
# and the answer fit comfortably inside NUM_CTX.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
# A small context window keeps llama3.2 (3B) entirely in 4 GB of VRAM.
NUM_CTX = int(os.getenv("NUM_CTX", "2048"))

# Upload limits. Parsing and embedding run locally, so huge files mean long waits.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "500"))
