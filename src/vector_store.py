"""Étape 5 du pipeline RAG : INDEXING & STORAGE (stockage dans ChromaDB).

Fonction principale : build_vector_store()
Fonctions associées : get_collection(), get_index_stats()

ChromaDB stocke, pour chaque chunk : son identifiant, son vecteur, son texte et ses
métadonnées (source, page...). La base est persistée sur disque dans data/vectorstore/,
il n'est donc pas nécessaire de recalculer les embeddings à chaque lancement.
Type d'index : HNSW (graphe de plus proches voisins approché) avec la distance cosinus.
"""
from __future__ import annotations

import logging

import chromadb

import config
from src.chunking import Chunk

logger = logging.getLogger(__name__)


def _client() -> chromadb.ClientAPI:
    config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.VECTORSTORE_DIR))


def build_vector_store(chunks: list[Chunk], embeddings: list[list[float]]) -> chromadb.Collection:
    """ÉTAPE 5 — INDEXING : (re)crée la collection et y indexe tous les chunks."""
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks mais {len(embeddings)} vecteurs")
    client = _client()
    if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)  # reconstruction propre, sans doublons
    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=None,                    # les vecteurs viennent de src/embeddings.py
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    # Vérification : le nombre de vecteurs stockés doit égaler le nombre de chunks
    if collection.count() != len(chunks):
        raise RuntimeError(f"Indexation incomplète : {collection.count()} / {len(chunks)}")
    logger.info("Indexation réussie : %d vecteurs dans '%s'", collection.count(), config.COLLECTION_NAME)
    return collection


def get_collection() -> chromadb.Collection | None:
    """Ouvre la collection existante, ou retourne None si l'index n'a pas encore été construit."""
    try:
        return _client().get_collection(config.COLLECTION_NAME, embedding_function=None)
    except Exception:
        return None


def get_index_stats(collection: chromadb.Collection) -> dict:
    """Retourne le nombre de vecteurs, leur dimension et le type d'index."""
    sample = collection.get(limit=1, include=["embeddings"])
    dimension = len(sample["embeddings"][0]) if len(sample["embeddings"]) else 0
    return {
        "collection": collection.name,
        "vector_count": collection.count(),
        "dimension": dimension,
        "index": "HNSW, distance cosinus",
        "path": str(config.VECTORSTORE_DIR),
    }


if __name__ == "__main__":
    # Construction complète de l'index (étapes 1 à 5) : python -m src.vector_store
    import time

    from src import embeddings
    from src.chunking import create_chunks
    from src.document_loader import load_documents
    from src.preprocessing import preprocess_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    chunks = create_chunks(preprocess_documents(load_documents()))

    start = time.perf_counter()
    vectors = embeddings.generate_embeddings([c.text for c in chunks])
    print(f"\nÉtape 4 — Embeddings : modèle '{config.EMBEDDING_MODEL}' (Ollama)")
    print(f"  {len(vectors)} vecteurs calculés en {time.perf_counter() - start:.1f} s")
    print(f"  Dimension d'un vecteur : {len(vectors[0])}")
    print(f"  Début du vecteur de '{chunks[0].chunk_id}' : {[round(x, 4) for x in vectors[0][:5]]} ...")

    stats = get_index_stats(build_vector_store(chunks, vectors))
    print("\nÉtape 5 — Indexation ChromaDB :")
    for key, value in stats.items():
        print(f"  {key:<13}: {value}")
