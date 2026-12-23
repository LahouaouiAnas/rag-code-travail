# ⚖️ Assistant RAG – Documents juridiques et administratifs

![Tests](https://github.com/TON_USERNAME/rag-code-travail/actions/workflows/tests.yml/badge.svg)

Assistant qui répond aux questions sur des documents juridiques et administratifs
(Code du travail marocain, arrêtés et documents d'une commune) **en citant ses sources** :
nom du document, article ou section, et page.

Il repose sur la technique **RAG** (Retrieval-Augmented Generation) et fonctionne
**100 % en local et gratuitement** grâce à un LLM open source (Ollama).

![Démo](demo1.png)

## Fonctionnalités

- **Plusieurs formats de documents** : PDF, Word (`.docx`), texte (`.txt`) et Markdown (`.md`).
- **Découpage adapté à la structure** de chaque document : par article, chapitre ou titre,
  ou par taille quand le document n'a pas de structure.
- **Recherche hybride** : sens du texte (embeddings) + mots-clés (TF-IDF, scikit-learn).
- **Réponses sourcées** et **anti-hallucination** : l'assistant refuse de répondre
  quand l'information n'est pas dans les documents.
- **Trois façons de l'utiliser** : interface de chat (Streamlit), API REST (FastAPI)
  ou terminal.
- **Tests automatiques** (pytest) lancés à chaque `push` par GitHub Actions.

## Fonctionnement

```
Documents (PDF, Word, TXT, MD)
   ↓ loaders      : lecture de chaque format → texte brut
   ↓ chunker      : découpage par titres (articles, chapitres) ou par taille
   ↓ index        : en-tête de contexte + embeddings → ChromaDB
Question
   ↓ retrieve     : recherche hybride (embeddings + TF-IDF) → 10 meilleurs extraits
   ↓ build_prompt : extraits + règles anti-hallucination + question
   ↓ ask_llm      : Qwen 2.5 (Ollama) rédige une réponse sourcée
```

1. **Lecture** : un *loader* par format renvoie toujours le même format de données.
   Ajouter un format = écrire une fonction et l'ajouter au dictionnaire `LOADERS`.
2. **Découpage** : le texte est coupé à chaque titre reconnu (« Article 6 », « Chapitre III »,
   « ## 1. … »), puis recoupé en morceaux d'environ 1 000 caractères si nécessaire,
   avec un chevauchement pour ne pas couper une idée en deux.
3. **En-têtes de contexte** : chaque morceau reçoit le nom et le sujet de son document,
   ainsi que son chapitre (ex. « arrete_municipal – Chapitre III : Sanctions – Article 6 »).
4. **Embeddings** : chaque morceau est transformé en vecteur
   (`paraphrase-multilingual-MiniLM-L12-v2`) et stocké dans **ChromaDB**.
5. **Recherche hybride** : pour chaque question, on combine un score de sens (embeddings)
   et un score de mots-clés (TF-IDF), normalisés entre 0 et 1.
6. **Génération** : un LLM local (**Qwen 2.5 7B** via Ollama, température 0) répond
   **uniquement** à partir des extraits fournis et cite ses sources.

## Technologies

Python · PyMuPDF · python-docx · sentence-transformers · ChromaDB · scikit-learn ·
Ollama (Qwen 2.5) · Streamlit · FastAPI · Docker · pytest · GitHub Actions

## Structure du projet

```
rag-code-travail/
├── rag/                  # le moteur RAG
│   ├── config.py         # tous les réglages (modèles, top-k, alpha...)
│   ├── pdf_utils.py      # extraction et nettoyage du texte des PDF
│   ├── loaders.py        # lecture des fichiers PDF, Word, TXT, Markdown
│   ├── chunker.py        # découpage par titres ou par taille
│   └── pipeline.py       # recherche hybride, prompt et appel au LLM
├── tests/                # tests automatiques (pytest)
├── experiments/          # essais d'apprentissage
├── data/                 # documents à indexer
├── index.py              # construit la base vectorielle
├── app.py                # interface de chat (Streamlit)
├── api.py                # API REST (FastAPI)
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/TON_USERNAME/rag-code-travail.git
cd rag-code-travail
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
```

Installe [Ollama](https://ollama.com), puis télécharge le modèle :

```bash
ollama pull qwen2.5:7b
```

Place tes documents dans `data/`. Le PDF du Code du travail est disponible sur
[adala.justice.gov.ma](https://adala.justice.gov.ma). Le dossier contient aussi
trois documents **fictifs** d'une commune, pour les tests.

## Utilisation

```bash
python index.py                      # construit la base (à relancer si data/ change)
python -m streamlit run app.py       # interface de chat
```

### API

```bash
python -m uvicorn api:app --reload
```

Documentation interactive : http://localhost:8000/docs

Exemple de requête `POST /ask` :

```json
{"question": "Quels documents faut-il pour un certificat de résidence ?"}
```

### Docker

```bash
docker compose up --build
```

Puis ouvre http://localhost:8501. Le modèle est téléchargé automatiquement au premier lancement.

## Tests

```bash
python -m pytest
```

15 tests couvrent la lecture des fichiers et le découpage (détection des titres,
taille des morceaux, chevauchement, articles sur plusieurs pages).
Ils sont lancés automatiquement à chaque `push` par GitHub Actions.

## Ce que j'ai appris

- **La recherche limite tout le système.** Pour « combien de jours de congé payé ? »,
  l'article 231 n'était pas dans les 5 premiers résultats : le LLM ne pouvait pas répondre.
  Passer à 10 extraits a réglé le problème.
- **Un petit LLM peut halluciner même avec les bonnes sources.** Il inventait des calculs
  faux. Une règle dans le prompt et une température à 0 ont corrigé ce comportement.
- **Les embeddings seuls ratent les mots-clés.** L'article fixant l'amende pour dépôt
  de déchets n'était jamais trouvé : il ne contient ni « déchets » ni « voie publique ».
  La **recherche hybride** (TF-IDF) et l'ajout du **sujet du document** dans chaque morceau
  l'ont fait remonter, et le LLM a pu relier l'interdiction (article 2) à l'amende (article 6).
- **Vérifier l'effet de chaque règle.** Un filtre « moins de 100 caractères » supprimait
  des articles courts mais importants. Il ne s'applique plus qu'aux morceaux sans titre.

## Limites connues

- Le LLM local (Qwen 7B) mélange parfois les sources quand plusieurs articles proches
  sont fournis : citations incomplètes ou attribuées au mauvais article.
- Le bon extrait n'est pas toujours classé en premier.
- Les notes de bas de page des PDF se mélangent parfois au texte.
- Chaque question est traitée indépendamment (pas de mémoire de conversation).
- Documents en français uniquement pour l'instant.

## Améliorations prévues

- [ ] Jeu d'évaluation (30 questions) pour mesurer la qualité de la recherche et des réponses
- [ ] Reranker et meilleur modèle d'embeddings (bge-m3)
- [ ] Documents en arabe, et OCR pour les documents scannés
- [ ] Mémoire de conversation
- [ ] Choix du LLM : local (Ollama) ou API (Claude)

## Avertissement

Projet éducatif : ne remplace pas un avis juridique professionnel.
Les documents de la commune fournis dans `data/` sont fictifs.
