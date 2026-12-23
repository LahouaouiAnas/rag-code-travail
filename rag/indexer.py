"""Turn documents into chunks + vectors stored in ChromaDB."""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from rag import config
from rag.chunker import chunk_document
from rag.loaders import LOADERS, load_file


def index_file(path, collection, model):
    """Index one file. Replace its old chunks if it was already indexed."""
    path = Path(path)
    sections = load_file(path)
    chunks = [c for c in chunk_document(sections)
              if c["title"] or len(c["text"]) >= config.MIN_CHARS]

    # Remove the old version of this document (if any)
    collection.delete(where={"source": path.name})
    if not chunks:
        return 0

    # The beginning of the document usually says what it is about
    intro = " ".join(sections[0]["text"].split())[:200]
    texts = [f"Document : {path.stem} ({intro})\n{c['text']}" for c in chunks]

    collection.add(
        ids=[f"{path.name}-{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=model.encode(texts).tolist(),
        metadatas=[{"source": path.name, "title": c["title"], "page": c["page"]}
                   for c in chunks],
    )
    return len(chunks)


def build_index():
    """Rebuild the whole collection from the files in data/."""
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=config.DB_DIR)
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(config.COLLECTION)

    total = 0
    for file in sorted(config.DATA_DIR.iterdir()):
        if file.suffix.lower() not in LOADERS:
            continue
        count = index_file(file, collection, model)
        print(f"{'✅' if count else '⚠️ '} {file.name} : {count} chunks")
        total += count
    print(f"\nTotal : {total} chunks indexés")