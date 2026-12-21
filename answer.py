import chromadb
import ollama
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("documents")


def retrieve(question, k=10):
    """Find the k most relevant articles for the question."""
    vector = model.encode(question).tolist()
    results = collection.query(query_embeddings=[vector], n_results=k)
    return list(zip(results["documents"][0], results["metadatas"][0]))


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

