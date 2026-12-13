"""Étape 3 du pipeline RAG : CHUNKING & METADATA (découpage en chunks).

Fonction principale : create_chunks()

Stratégie : découpage récursif par caractères (RecursiveCharacterTextSplitter de
LangChain Text Splitters). Le découpeur essaie d'abord de couper entre paragraphes,
puis entre phrases, puis entre mots, pour ne pas couper une idée au milieu.
Le découpage se fait PAGE PAR PAGE : chaque chunk appartient donc à une seule page,
ce qui permet de citer un numéro de page exact dans la réponse.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE
from src.preprocessing import CleanPage

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Un morceau de texte prêt à être vectorisé, avec ses métadonnées."""
    chunk_id: str      # identifiant unique, ex. "tunisia.pdf_p2_c0"
    text: str
    metadata: dict     # source, page, chunk_index, char_count


def create_chunks(pages: list[CleanPage],
                  chunk_size: int = CHUNK_SIZE,
                  chunk_overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """ÉTAPE 3 — CHUNKING : découpe chaque page en chunks et leur associe des métadonnées."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",  # le point reste à la fin de la phrase précédente
    )
    chunks: list[Chunk] = []
    for page in pages:
        for i, piece in enumerate(splitter.split_text(page.text)):
            piece = piece.strip()
            if not piece:
                continue
            chunk_id = f"{page.source}_p{page.page_number}_c{i}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=piece,
                metadata={
                    "source": page.source,
                    "page": page.page_number,
                    "chunk_index": i,
                    "char_count": len(piece),
                },
            ))
    logger.info("%d chunks créés (chunk_size=%d, chunk_overlap=%d)",
                len(chunks), chunk_size, chunk_overlap)
    return chunks


if __name__ == "__main__":
    # Vérification de l'étape 3 : python -m src.chunking
    from collections import Counter

    from src.document_loader import load_documents
    from src.preprocessing import preprocess_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    chunks = create_chunks(preprocess_documents(load_documents()))

    sizes = [c.metadata["char_count"] for c in chunks]
    print(f"\nParamètres : chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP} (caractères)")
    print(f"Nombre total de chunks : {len(chunks)}")
    for source, n in Counter(c.metadata["source"] for c in chunks).items():
        print(f"  - {source:<40} {n} chunks")
    print(f"Taille des chunks : min={min(sizes)}, max={max(sizes)}, "
          f"moyenne={sum(sizes) / len(sizes):.0f} caractères")

    # Deux chunks réels, issus de deux documents différents
    for c in (chunks[0], next(c for c in chunks if c.chunk_id == "tunisia.pdf_p2_c0")):
        print(f"\n--- {c.chunk_id} ---")
        print(f"Métadonnées : {c.metadata}")
        print(f"Contenu : {c.text}")
