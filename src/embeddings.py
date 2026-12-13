"""Étape 4 du pipeline RAG : EMBEDDINGS (vectorisation des chunks).

Fonction principale : generate_embeddings()   (chunks -> vecteurs)
Fonction associée   : embed_query()           (question -> vecteur, utilisée à l'étape 6)

Modèle : nomic-embed-text, exécuté en local par Ollama.
Ce modèle a été entraîné avec des préfixes de tâche : on préfixe les chunks par
"search_document: " et les questions par "search_query: ", comme le recommande sa
documentation. Cela améliore la correspondance question -> passage.
"""
from __future__ import annotations

import logging

import ollama

from config import EMBEDDING_MODEL, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32  # nombre de chunks envoyés à Ollama par requête


def get_client() -> ollama.Client:
    """Crée un client Ollama et vérifie que le serveur répond."""
    client = ollama.Client(host=OLLAMA_BASE_URL)
    try:
        client.list()
    except Exception as exc:
        raise ConnectionError(
            f"Ollama ne répond pas sur {OLLAMA_BASE_URL}. "
            "Vérifiez qu'Ollama est lancé (application Ollama ou commande 'ollama serve')."
        ) from exc
    return client


def _embed(client: ollama.Client, texts: list[str]) -> list[list[float]]:
    try:
        response = client.embed(model=EMBEDDING_MODEL, input=texts)
    except ollama.ResponseError as exc:
        raise RuntimeError(
            f"Erreur Ollama avec le modèle '{EMBEDDING_MODEL}' : {exc.error}. "
            f"Si le modèle manque : ollama pull {EMBEDDING_MODEL}"
        ) from exc
    return [list(v) for v in response.embeddings]


def generate_embeddings(texts: list[str], client: ollama.Client | None = None) -> list[list[float]]:
    """ÉTAPE 4 — EMBEDDINGS : calcule un vecteur pour chaque texte de chunk."""
    client = client or get_client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [DOCUMENT_PREFIX + t for t in texts[start:start + BATCH_SIZE]]
        vectors.extend(_embed(client, batch))
        logger.info("Embeddings : %d / %d", len(vectors), len(texts))
    return vectors


def embed_query(question: str, client: ollama.Client | None = None) -> list[float]:
    """Vectorise une question avec le même modèle que les chunks (utilisé à l'étape 6)."""
    client = client or get_client()
    return _embed(client, [QUERY_PREFIX + question])[0]
