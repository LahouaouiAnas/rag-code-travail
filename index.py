from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from loaders import LOADERS, load_file
from chunker import chunk_document

DATA_DIR = Path("data")
MIN_CHARS = 100  # ignore chunks that are too short to be useful

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="chroma_db")

# Start from an empty collection at each indexing
try:
    client.delete_collection("documents")
except Exception:
    pass
collection = client.create_collection("documents")

total = 0
for file in sorted(DATA_DIR.iterdir()):
    if file.suffix.lower() not in LOADERS:
        continue  # unsupported file (e.g. .json): skip it

    chunks = [c for c in chunk_document(load_file(file))
    if c["title"] or len(c["text"]) >= MIN_CHARS]
    if not chunks:
        print(f"⚠️  {file.name} : aucun texte utile")
        continue

    texts = [f"Document : {file.stem}\n{c['text']}" for c in chunks]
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