# Assistant documentaire RAG — Tourisme en Tunisie

Mini-projet du module **Prompt Engineering & Agentic IA** (5ème année Génie Informatique DS, AU 2026/2027).

Application Python de question-réponse fondée sur le **Retrieval-Augmented Generation (RAG)** : elle répond aux questions sur le tourisme en Tunisie (sites archéologiques, histoire, villes, conseils pratiques) **uniquement à partir d'un corpus de 3 PDF**, cite ses sources (document + page) et refuse de répondre lorsque l'information est absente du corpus.

Tout tourne **en local** avec Ollama : aucune clé API, aucun service payant.

---

## 1. Architecture RAG

```
PDF ──► 1. Loading ──► 2. Parsing & nettoyage ──► 3. Chunking + métadonnées
                                                         │
                                                         ▼
                         5. Indexation ChromaDB ◄── 4. Embeddings (nomic-embed-text)
                                  │
Question ──► embed_query ──► 6. Retrieval Top-K ──► 7. Prompt augmenté ──► 8. LLM (llama3.1:8b)
                                                                               │
                                                Réponse + sources [n] (document, page) ou refus
```

### Traçabilité : fichier et fonction de chaque étape

| Étape du pipeline | Fichier | Fonction |
|---|---|---|
| 1. Loading | `src/document_loader.py` | `load_documents()` |
| 2. Parsing & Preprocessing | `src/preprocessing.py` | `preprocess_documents()`, `clean_text()` |
| 3. Chunking & Metadata | `src/chunking.py` | `create_chunks()` |
| 4. Embeddings | `src/embeddings.py` | `generate_embeddings()` (chunks), `embed_query()` (question) |
| 5. Indexing & Storage | `src/vector_store.py` | `build_vector_store()`, `get_index_stats()` |
| 6. Retrieval | `src/retrieval.py` | `retrieve_documents()` |
| 7. Context Augmentation | `src/prompt_template.py` | `build_prompt()` (`SYSTEM_PROMPT`, `USER_TEMPLATE`) |
| 8. Answer Generation | `src/rag_pipeline.py` | `generate_answer()`, `extract_cited_sources()` ; appel LLM : `src/llm.py` → `call_llm()` |
| Interface | `app.py` | application Streamlit |
| Évaluation T1-T5 | `src/evaluation.py` | `run_evaluation()` |

### Mécanisme de refus (2 niveaux, dans `generate_answer()`)
1. **Avant le LLM** : si le meilleur chunk a une similarité cosinus < `MIN_RELEVANCE` (0.60), la question est hors sujet : refus sans appeler le LLM.
2. **Après le LLM** : le prompt impose une phrase de refus exacte. Si le LLM la renvoie, ou si sa réponse ne cite aucun passage `[n]`, l'application affiche un refus **sans aucune source**. Les numéros de citation inexistants sont ignorés : aucune source ne peut être inventée.

## 2. Technologies et justification

| Rôle | Outil | Pourquoi |
|---|---|---|
| Parsing PDF | PyMuPDF | Extraction rapide et fiable page par page (numéros de page conservés), y compris sur les PDF mis en page avec InDesign |
| Chunking | LangChain Text Splitters (`RecursiveCharacterTextSplitter`) | Coupe d'abord entre paragraphes, puis phrases, puis mots : les idées restent entières |
| Embeddings | `nomic-embed-text` via Ollama (768 dimensions) | Local, gratuit, fenêtre de 8 192 tokens, préfixes `search_document:` / `search_query:` |
| Vector store | ChromaDB (persistant, index HNSW, distance cosinus) | Stocke vecteurs + texte + métadonnées, sans serveur à installer |
| LLM | `llama3.1:8b` via Ollama, température 0.1 | Local, suit bien les consignes « contexte uniquement » et le format de citation |
| Interface | Streamlit | Interface web en Python pur, mode diagnostic facile à construire |

Paramètres (fichier `config.py`) : `CHUNK_SIZE = 800` caractères, `CHUNK_OVERLAP = 150`, `TOP_K = 4`, `MIN_RELEVANCE = 0.60`.

## 3. Corpus

| Document | Format | Pages | Source |
|---|---|---|---|
| Siam Society — *A Cultural Trip to Tunisia* (study trip, mars 2020) | PDF | 6 | https://thesiamsociety.org/wp-content/uploads/2021/08/Study-Trip-Tunisia-3-13-Mar-2020.pdf |
| Archaeological Institute of America — *Tunisia: Phoenicians to Romans, Mosaics to Mosques* (oct. 2021) | PDF | 12 | https://www.archaeological.org/wp-content/uploads/2019/05/Tunisia-10-21.pdf |
| Traveler.sa — *Your guide to Tunisia* (oct. 2026) | PDF | 9 | https://guides.traveler.sa/en/tunisia.pdf |

Total : 27 pages, en anglais, texte extractible (pas d'OCR). Les fichiers sont fournis dans `data/documents/`. Si l'un d'eux manque, téléchargez-le depuis l'URL ci-dessus et placez-le dans ce dossier sous le même nom.

## 4. Installation (Windows / PowerShell)

Prérequis : **Python 3.11 ou 3.12** et **[Ollama](https://ollama.com/download)** installé et lancé.

```powershell
git clone https://github.com/ferdaws2004/MiniProjet_RAG.git
cd MiniProjet_RAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # si refusé : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

## 5. Configuration

Aucune clé API n'est nécessaire. Pour changer un réglage, copiez `.env.example` en `.env` et modifiez-le :

```powershell
Copy-Item .env.example .env
```

Variables : `OLLAMA_BASE_URL`, `LLM_MODEL`, `EMBEDDING_MODEL`, `TOP_K`, `MIN_RELEVANCE`. Le fichier `.env` est exclu de Git.

## 6. Exécution

```powershell
# Construire l'index (étapes 1 à 5) — à faire une fois, ~15 s
python -m src.vector_store

# Lancer l'interface
python -m streamlit run app.py
```
Ouvrez ensuite http://127.0.0.1:8501. L'index peut aussi être construit depuis la barre latérale (« (Re)construire l'index »).

Chaque étape peut être vérifiée seule en ligne de commande :
```powershell
python -m src.document_loader          # étape 1 : documents chargés
python -m src.preprocessing            # étape 2 : texte avant / après nettoyage
python -m src.chunking                 # étape 3 : nombre de chunks et 2 exemples
python -m src.vector_store             # étapes 4-5 : dimension et nombre de vecteurs
python -m src.retrieval "When was the Great Mosque of Kairouan built?"     # étape 6
python -m src.rag_pipeline "When was the Great Mosque of Kairouan built?"  # étapes 6 à 8
```

## 7. Évaluation et tests

```powershell
python -m src.evaluation      # exécute T1 à T5, écrit results/evaluation_results.md et .json
python -m pytest tests -q     # tests unitaires (nettoyage, métadonnées, citations)
```

## 8. Interface Streamlit

- **Vue principale** : question, bouton « Poser la question », réponse, sources (document + page), historique de la session.
- **Barre latérale** : documents chargés (nom, format, pages), état de l'index, reconstruction de l'index, réglages Top-K et seuil de refus.
- **Mode diagnostic** : texte brut / nettoyé par page, tableau des chunks et métadonnées, statistiques de l'index (nombre de vecteurs, dimension), Top-K de la dernière question avec scores, prompt exact envoyé au LLM.

## 9. Structure du projet

```
rag-mini-project/
├── app.py                  # interface Streamlit
├── config.py               # chemins, modèles et paramètres
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── documents/          # les 3 PDF du corpus
│   └── vectorstore/        # index ChromaDB (généré, non versionné)
├── src/
│   ├── document_loader.py  # étape 1
│   ├── preprocessing.py    # étape 2
│   ├── chunking.py         # étape 3
│   ├── embeddings.py       # étape 4
│   ├── vector_store.py     # étape 5
│   ├── retrieval.py        # étape 6
│   ├── prompt_template.py  # étape 7
│   ├── llm.py              # appel Ollama
│   ├── rag_pipeline.py     # étape 8 + refus
│   └── evaluation.py       # tests T1-T5
├── tests/
│   └── test_rag.py
└── results/                # résultats d'évaluation
```

## 10. Limites connues

- Les scores de similarité de `nomic-embed-text` sont resserrés (≈ 0.68–0.84 pour toute question touristique) : le seuil ne distingue que les questions hors sujet, le refus des questions proches du thème repose sur le LLM.
- Le guide Traveler.sa est une mise en page en fiches : son texte extrait est peu structuré, ce qui peut faire descendre ses chunks dans le classement.
- Corpus en anglais : les questions en anglais donnent les meilleurs résultats.
