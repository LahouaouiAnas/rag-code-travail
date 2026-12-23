from pathlib import Path
from rag import config

import chromadb
from sentence_transformers import SentenceTransformer

from rag.loaders import LOADERS, load_file
from rag.chunker import chunk_document

DATA_DIR = config.DATA_DIR  # ignore chunks that are too short to be useful

model = SentenceTransformer(config.EMBEDDING_MODEL)
client = chromadb.PersistentClient(path=config.DB_DIR)

# Start from an empty collection at each indexing
try:
    client.delete_collection(config.COLLECTION)
except Exception:
    pass
collection = client.create_collection(config.COLLECTION)

total = 0
for file in sorted(DATA_DIR.iterdir()):
    if file.suffix.lower() not in LOADERS:
        continue  # unsupported file (e.g. .json): skip it

    chunks = [c for c in chunk_document(load_file(file))
    if c["title"] or len(c["text"]) >= config.MIN_CHARS]
    if not chunks:
        print(f"⚠️  {file.name} : aucun texte utile")
        continue

    sections = load_file(file)
    chunks = [c for c in chunk_document(sections)
              if c["title"] or len(c["text"]) >= config.MIN_CHARS]    
        # The beginning of the document usually says what it is about
    intro = " ".join(sections[0]["text"].split())[:200]
    texts = [f"Document : {file.stem} ({intro})\n{c['text']}" for c in chunks]
    collection.add(
        ids=[f"{file.name}-{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=model.encode(texts).tolist(),
        metadatas=[{"source": file.name, "title": c["title"], "page": c["page"]}
                   for c in chunks],
    )
    total += len(chunks)
    print(f"✅ {file.name} : {len(chunks)} chunks")

print(f"\nTotal : {total} chunks indexés")