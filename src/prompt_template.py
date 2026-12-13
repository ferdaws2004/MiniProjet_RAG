"""Étape 7 du pipeline RAG : CONTEXT AUGMENTATION (construction du prompt).

Fonction principale : build_prompt()

Le prompt contient : des instructions système (répondre UNIQUEMENT à partir du
contexte, citer les passages, refuser sinon), les passages récupérés numérotés
[1], [2]... avec leur source et leur page, puis la question de l'utilisateur.
"""
from __future__ import annotations

from config import REFUSAL_MESSAGE
from src.retrieval import RetrievedChunk

SYSTEM_PROMPT = f"""You are a document assistant about tourism in Tunisia.
Answer the user's question using ONLY the numbered context passages provided.

Rules:
1. Use only facts stated in the passages. Never use outside knowledge and never guess.
2. After each fact, cite the passage it comes from with its number in square brackets, e.g. [1] or [2][3].
3. Only cite passage numbers that exist in the context. Never invent sources or page numbers.
4. If the passages do not contain the answer, reply with exactly this sentence and nothing else:
"{REFUSAL_MESSAGE}"
5. Answer in the same language as the question, clearly and concisely."""

USER_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer (with citations like [1]):"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Met en forme les passages : numéro, source, page, puis texte."""
    return "\n\n".join(
        f"[{i}] (source: {c.source}, page {c.page})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """ÉTAPE 7 — AUGMENTATION : assemble les messages (système + contexte + question) pour le LLM."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=format_context(chunks),
                                                         question=question)},
    ]
