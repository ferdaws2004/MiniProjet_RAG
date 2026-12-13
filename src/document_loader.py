"""Étape 1 du pipeline RAG : LOADING (chargement des documents).

Fonction principale : load_documents()
Rôle : repérer les fichiers du corpus, les ouvrir avec PyMuPDF et lire le texte brut
de chaque page, en conservant le nom du document, son format et le numéro de page.
Le nettoyage du texte se fait à l'étape 2 (src/preprocessing.py).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF

from config import DOCUMENTS_DIR, SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class RawPage:
    """Texte brut d'une page, tel qu'extrait du PDF."""
    page_number: int  # numérotation humaine : 1 = première page
    text: str


@dataclass
class LoadedDocument:
    """Un document du corpus et ses informations d'identification."""
    name: str          # nom du fichier, ex. "tunisia.pdf"
    path: Path
    file_format: str   # ex. "PDF"
    num_pages: int
    title: str         # titre lu dans les métadonnées du PDF (peut être vide)
    pages: list[RawPage] = field(default_factory=list)


def list_document_files(directory: Path = DOCUMENTS_DIR) -> list[Path]:
    """Retourne les fichiers du dossier dont l'extension est supportée, triés par nom."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Dossier du corpus introuvable : {directory}")
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def load_pdf(path: Path) -> LoadedDocument:
    """Ouvre un PDF et lit le texte brut de chaque page."""
    with pymupdf.open(path) as pdf:
        pages = [RawPage(page_number=i + 1, text=page.get_text("text"))
                 for i, page in enumerate(pdf)]
        return LoadedDocument(
            name=path.name,
            path=path,
            file_format="PDF",
            num_pages=pdf.page_count,
            title=(pdf.metadata or {}).get("title", "") or "",
            pages=pages,
        )


def load_documents(directory: Path = DOCUMENTS_DIR) -> list[LoadedDocument]:
    """ÉTAPE 1 — LOADING : charge tous les documents du corpus.

    Un fichier illisible ou corrompu est signalé dans les logs et ignoré,
    sans arrêter le chargement des autres documents.
    """
    documents: list[LoadedDocument] = []
    for path in list_document_files(directory):
        try:
            doc = load_pdf(path)
        except Exception as exc:  # fichier corrompu, protégé par mot de passe, etc.
            logger.error("Échec du chargement de %s : %s", path.name, exc)
            continue
        documents.append(doc)
        logger.info("Chargé : %s (%d pages)", doc.name, doc.num_pages)
    if not documents:
        raise RuntimeError(f"Aucun document valide trouvé dans {directory}")
    return documents


if __name__ == "__main__":
    # Vérification de l'étape 1 : python -m src.document_loader
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    docs = load_documents()
    print(f"\n{len(docs)} documents chargés :")
    for d in docs:
        print(f"  - {d.name:<40} format={d.file_format}  pages={d.num_pages}  titre='{d.title}'")
    print(f"Total : {sum(d.num_pages for d in docs)} pages")
