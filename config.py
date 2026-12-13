"""Configuration centrale du projet RAG (chemins et paramètres).

Toutes les valeurs modifiables sont regroupées ici pour être citées dans la fiche-réponse.
Les valeurs peuvent être surchargées par un fichier .env (voir .env.example).
"""
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

# --- Chemins ---
BASE_DIR: Path = Path(__file__).resolve().parent
DOCUMENTS_DIR: Path = BASE_DIR / "data" / "documents"
VECTORSTORE_DIR: Path = BASE_DIR / "data" / "vectorstore"

# --- Formats de documents acceptés par le loader ---
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf",)

# --- Ollama (LLM et embeddings exécutés en local) ---
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3.1:8b")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# --- Chunking (étape 3) ---
CHUNK_SIZE: int = 800      # en caractères
CHUNK_OVERLAP: int = 150   # en caractères

# --- Vector store (étape 5) ---
COLLECTION_NAME: str = "tunisia_tourism"

# --- Retrieval et génération (étapes 6 à 8) ---
TOP_K: int = int(os.getenv("TOP_K", "4"))
# Refus niveau 1 : score de similarité cosinus (0 à 1) minimal du meilleur chunk.
# Calibrage réel : avec nomic-embed-text, les scores des questions touristiques sont
# tous entre 0.68 et 0.84, qu'elles aient une réponse ou non (question absente "train
# Tunis-Sousse" : 0.728). Le seuil ne sert donc qu'à écarter les questions hors sujet ;
# les questions sur la Tunisie sans réponse sont refusées par le LLM (refus niveau 2).
MIN_RELEVANCE: float = float(os.getenv("MIN_RELEVANCE", "0.60"))
LLM_TEMPERATURE: float = 0.1  # faible : réponses factuelles et reproductibles
REFUSAL_MESSAGE: str = "I could not find this information in the provided documents."
