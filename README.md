# ⚖️ Assistant RAG – Code du travail marocain

Assistant qui répond aux questions sur le Code du travail marocain
**en citant les articles sources**, grâce à la technique RAG
(Retrieval-Augmented Generation). 100 % local et gratuit avec Ollama.

![Démo](demo.png)

## Fonctionnement

1. **Extraction** : le PDF du Code du travail (201 pages) est lu avec PyMuPDF, puis nettoyé.
2. **Découpage par article** : 589 articles, chacun avec son numéro et sa page.
   L'article est l'unité de sens d'un texte de loi : un découpage fixe
   aurait coupé des articles en deux.
3. **Embeddings** : chaque article est transformé en vecteur
   (`paraphrase-multilingual-MiniLM-L12-v2`) et stocké dans **ChromaDB**.
4. **Recherche** : la question est vectorisée, et les 10 articles les plus proches sont retrouvés.
5. **Génération** : un LLM local (**Qwen 2.5 7B** via Ollama) répond
   **uniquement** à partir de ces articles, et les cite.

## Technologies

Python · PyMuPDF · sentence-transformers · ChromaDB · Ollama (Qwen 2.5) · Streamlit

## Installation

```bash
git clone https://github.com/LahouaouiAnas/rag-code-travail.git
cd rag-code-travail
pip install -r requirements.txt
```

Installe [Ollama](https://ollama.com), puis télécharge le modèle :

```bash
ollama pull qwen2.5:7b
```

## Utilisation

```bash
python index.py          # crée la base vectorielle (une seule fois)
streamlit run app.py     # lance l'interface
```

## Ce que j'ai appris

- **La qualité de la recherche limite tout le système** : pour « combien de jours
  de congé payé ? », l'article 231 n'était pas dans le top 5, et le LLM
  ne pouvait donc pas répondre. Passer à 10 articles a réglé le problème.
- **Un petit LLM peut halluciner même avec les bonnes sources** : il inventait
  des calculs faux. Une règle dans le prompt et une température à 0 ont corrigé ce comportement.
- **Anti-hallucination** : à une question hors sujet (« capitale de la France ? »),
  l'assistant répond qu'il ne trouve pas l'information, au lieu d'inventer.

## Limites connues

- Le modèle d'embeddings est petit : le bon article n'est pas toujours classé en premier.
- Le LLM ne garde pas la mémoire de la conversation (chaque question est indépendante).
- Version consolidée du Code du travail datant de 2011.

## Améliorations prévues

- [ ] Jeu d'évaluation (30 questions) pour mesurer la qualité de la recherche
- [ ] Meilleur modèle d'embeddings, recherche hybride et reranker
- [ ] Support de plusieurs fichiers (PDF, Word, texte)
- [ ] Docker

## Avertissement

Projet éducatif : ne remplace pas un avis juridique professionnel.

## API

```bash
python -m uvicorn api:app --reload
```

Documentation interactive : http://localhost:8000/docs