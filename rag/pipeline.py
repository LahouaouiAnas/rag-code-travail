import chromadb
import ollama
from rag import config
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer(config.EMBEDDING_MODEL)
client = chromadb.PersistentClient(path=config.DB_DIR)
collection = client.get_collection(config.COLLECTION)


# Load all chunks once, at startup
data = collection.get(include=[config.COLLECTION, "metadatas", "embeddings"])
DOCS = data[config.COLLECTION]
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


def retrieve(question, k=config.TOP_K, alpha=config.ALPHA):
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
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": config.TEMPERATURE},
    )
    return response["message"]["content"]

if __name__ == "__main__":
    while True:
        question = input("\nTa question (ou 'q' pour quitter) : ")
        if question.strip().lower() == "q":
            break
        passages = retrieve(question)
        print("\nRéponse :\n" + ask_llm(build_prompt(question, passages)))

