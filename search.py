import json
from sentence_transformers import SentenceTransformer, util

with open("data/articles.json", encoding="utf-8") as f:
    articles = json.load(f)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
texts = [a["text"] for a in articles]
article_vectors = model.encode(texts, show_progress_bar=True)


while True:
    question = input("\nTa question (ou 'q' pour quitter) : ")
    if question == "q":
        break

    question_vector = model.encode(question)
    results = util.semantic_search(question_vector, article_vectors, top_k=5)[0]

    for r in results:
        a = articles[r["corpus_id"]]
        print(f"Article {a['article']} (page {a['page']}) - score {r['score']:.2f}")
        print("", a["text"][:150], "...\n")