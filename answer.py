import chromadb
import ollama
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("documents")


# Load all chunks once, at startup
data = collection.get(include=["documents", "metadatas", "embeddings"])
DOCS = data["documents"]
METAS = data["metadatas"]
DOC_VECTORS = np.array(data["embeddings"])

# TF-IDF learns the vocabulary of our documents (scikit-learn)
vectorizer = TfidfVectorizer(strip_accents="unicode")
TFIDF_MATRIX = vectorizer.fit_transform(DOCS)


def normalize(scores):
    """Put scores between 0 and 1 so that both methods are comparable."""
    low, high = scores.min(), scores.max()
    if high == low:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def retrieve(question, k=10, alpha=0.5):
    """Hybrid search: alpha × meaning (embeddings) + (1 - alpha) × keywords (TF-IDF)."""
    question_vector = model.encode(question).reshape(1, -1)
    semantic = cosine_similarity(question_vector, DOC_VECTORS)[0]
    keyword = cosine_similarity(vectorizer.transform([question]), TFIDF_MATRIX)[0]

    scores = alpha * normalize(semantic) + (1 - alpha) * normalize(keyword)
    best = np.argsort(scores)[::-1][:k]
    return [(DOCS[i], METAS[i]) for i in best]



def build_prompt(question, passages):
    """Build the message sent to the LLM: sources + rules + question."""
    context = ""
    for text, meta in passages:
        context += f"[Source : {meta['source']} – {meta['title'] or 'sans titre'}]\n{text}\n\n"
    return f"""Voici des extraits de documents :

    
{context}
Règles :
- Réponds UNIQUEMENT à partir de ces extraits.
- Après chaque information, cite sa source entre parenthèses : le nom du document et l'article ou le titre, par exemple (code_travail.pdf, Article 14).
- Ne donne pas d'exemples ni de calculs qui ne figurent pas dans les extraits.
- Si et SEULEMENT SI aucun extrait ne permet de répondre, écris uniquement : "Je ne trouve pas cette information dans les documents." Sinon, n'écris jamais cette phrase.

Question : {question}"""


def ask_llm(prompt):
    """Send the prompt to Ollama and return the answer."""
    response = ollama.chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return response["message"]["content"]

if __name__ == "__main__":
    while True:
        question = input("\nTa question (ou 'q' pour quitter) : ")
        if question.strip().lower() == "q":
            break
        passages = retrieve(question)
        print("\nRéponse :\n" + ask_llm(build_prompt(question, passages)))

