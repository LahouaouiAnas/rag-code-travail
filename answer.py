import chromadb
import ollama
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("code_travail")


def retrieve(question, k=10):
    """Find the k most relevant articles for the question."""
    vector = model.encode(question).tolist()
    results = collection.query(query_embeddings=[vector], n_results=k)
    return list(zip(results["documents"][0], results["metadatas"][0]))


def build_prompt(question, passages):
    """Build the message sent to the LLM: articles + rules + question."""
    context = ""
    for text, meta in passages:
        context += f"[Article {meta['article']}] {text}\n\n"
    return f"""Voici des extraits du Code du travail marocain :

    
{context}
Règles :
- Réponds UNIQUEMENT à partir de ces extraits.
- Cite les articles utilisés, par exemple (Article 231).
- Si la réponse n'est pas dans les extraits, dis : "Je ne trouve pas cette information dans le Code du travail."
- Ne donne pas d'exemples ni de calculs qui ne figurent pas dans les extraits.

Question : {question}"""


def ask_llm(prompt):
    """Send the prompt to Ollama and return the answer."""
    response = ollama.chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return response["message"]["content"]


while True:
    question = input("\nTa question (ou 'q' pour quitter) : ")
    if question.strip().lower() == "q":
        break
    passages = retrieve(question)
    print("\nRéponse :\n" + ask_llm(build_prompt(question, passages)))