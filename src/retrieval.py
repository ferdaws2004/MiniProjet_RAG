"""Étape 6 du pipeline RAG : RETRIEVAL (recherche des chunks pertinents).

Fonction principale : retrieve_documents()

La question est vectorisée avec le même modèle que les chunks (embed_query), puis
ChromaDB renvoie les Top-K chunks les plus proches. ChromaDB renvoie une distance
cosinus ; on la convertit en score de similarité : score = 1 - distance
(1 = sens identique, 0 = aucun rapport).
"""
from __future__ import annotations

from dataclasses import dataclass

from config import TOP_K
from src.embeddings import embed_query
from src.vector_store import get_collection


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    score: float  # similarité cosinus, entre 0 et 1


def retrieve_documents(question: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
    """ÉTAPE 6 — RETRIEVAL : retourne les top_k chunks les plus similaires à la question."""
    collection = get_collection()
    if collection is None or collection.count() == 0:
        raise RuntimeError("Index vide : lancez d'abord 'python -m src.vector_store'.")
    result = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        RetrievedChunk(
            chunk_id=cid,
            text=doc,
            source=meta["source"],
            page=int(meta["page"]),
            score=round(1.0 - dist, 4),
        )
        for cid, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                        result["metadatas"][0], result["distances"][0])
    ]


if __name__ == "__main__":
    # Vérification de l'étape 6 : python -m src.retrieval "votre question"
    import sys

    question = " ".join(sys.argv[1:]) or "What is the currency of Tunisia?"
    print(f"Question : {question}\nTop-{TOP_K} chunks récupérés :")
    for rank, c in enumerate(retrieve_documents(question), start=1):
        print(f"\n[{rank}] score={c.score:.4f} | {c.source} | page {c.page} | {c.chunk_id}")
        print(f"    {c.text[:300]}...")
