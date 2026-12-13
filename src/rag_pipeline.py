"""Étape 8 du pipeline RAG : ANSWER GENERATION (réponse + sources + refus).

Fonction principale : generate_answer()

Enchaînement : retrieve_documents() (étape 6) -> build_prompt() (étape 7)
-> call_llm() -> extraction des citations [n] -> sources (document + page).

Mécanisme de refus, à deux niveaux :
  1. Avant le LLM : si le meilleur chunk a un score < MIN_RELEVANCE, le corpus ne
     contient rien de pertinent : on refuse SANS appeler le LLM.
  2. Après le LLM : le prompt impose une phrase de refus exacte ; si le LLM la
     renvoie, ou s'il ne cite aucun passage, la réponse est traitée comme un refus
     et AUCUNE source n'est affichée (pas de citation inventée).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config import MIN_RELEVANCE, REFUSAL_MESSAGE, TOP_K
from src.llm import call_llm
from src.prompt_template import build_prompt
from src.retrieval import RetrievedChunk, retrieve_documents

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class RAGAnswer:
    question: str
    answer: str
    refused: bool
    refusal_reason: str = ""
    sources: list[dict] = field(default_factory=list)          # passages réellement cités
    retrieved: list[RetrievedChunk] = field(default_factory=list)  # Top-K (mode diagnostic)
    prompt: list[dict] = field(default_factory=list)


def extract_cited_sources(answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Retourne les passages cités [n] dans la réponse. Un numéro hors limites est ignoré."""
    sources, seen = [], set()
    for match in _CITATION.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.add(n)
            c = chunks[n - 1]
            sources.append({"ref": n, "source": c.source, "page": c.page,
                            "chunk_id": c.chunk_id, "score": c.score})
    return sorted(sources, key=lambda s: s["ref"])


def generate_answer(question: str, top_k: int = TOP_K,
                    min_relevance: float = MIN_RELEVANCE) -> RAGAnswer:
    """ÉTAPE 8 — GENERATION : produit la réponse finale avec ses sources, ou un refus."""
    chunks = retrieve_documents(question, top_k)
    best = max((c.score for c in chunks), default=0.0)

    # Refus niveau 1 : rien de suffisamment proche dans le corpus
    if best < min_relevance:
        return RAGAnswer(question, REFUSAL_MESSAGE, refused=True,
                         refusal_reason=f"meilleur score {best:.3f} < seuil {min_relevance}",
                         retrieved=chunks)

    messages = build_prompt(question, chunks)
    answer = call_llm(messages)
    sources = extract_cited_sources(answer, chunks)

    # Refus niveau 2 : le LLM indique que le contexte ne contient pas la réponse,
    # ou sa réponse ne cite aucun passage (donc rien ne permet de la vérifier)
    llm_refused = REFUSAL_MESSAGE.lower().rstrip(".") in answer.lower()
    if llm_refused or not sources:
        reason = ("le LLM a jugé le contexte insuffisant" if llm_refused
                  else "réponse sans aucune citation : non vérifiable")
        return RAGAnswer(question, REFUSAL_MESSAGE, refused=True, refusal_reason=reason,
                         retrieved=chunks, prompt=messages)

    return RAGAnswer(question, answer, refused=False, sources=sources,
                     retrieved=chunks, prompt=messages)


if __name__ == "__main__":
    # Vérification des étapes 6 à 8 : python -m src.rag_pipeline "votre question"
    import sys

    question = " ".join(sys.argv[1:]) or "What is the currency of Tunisia?"
    result = generate_answer(question)
    print(f"Question : {question}\n\nTop-{len(result.retrieved)} chunks récupérés (étape 6) :")
    for i, c in enumerate(result.retrieved, start=1):
        print(f"  [{i}] score={c.score:.4f} | {c.source} p.{c.page} | {c.text[:90]}...")
    print(f"\nRéponse (étape 8) :\n{result.answer}")
    if result.refused:
        print(f"\n-> REFUS ({result.refusal_reason}) — aucune source affichée")
    else:
        print("\nSources citées :")
        for s in result.sources:
            print(f"  [{s['ref']}] {s['source']}, page {s['page']} (score {s['score']:.4f})")
