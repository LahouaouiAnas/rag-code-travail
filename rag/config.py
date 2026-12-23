"""All project settings in one place."""
import os
from pathlib import Path

# Paths
DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION = "documents"

# Embedding model (must be the same for indexing and searching!)
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Chunking
MAX_CHUNK_SIZE = 1000
OVERLAP_LINES = 1
MIN_CHARS = 100

# Retrieval
TOP_K = 10
ALPHA = 0.5  # 1.0 = meaning only, 0.0 = keywords only

# LLM (can be changed without touching the code, e.g. in Docker)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
TEMPERATURE = 0