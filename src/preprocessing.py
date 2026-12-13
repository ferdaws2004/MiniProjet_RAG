"""Étape 2 du pipeline RAG : PARSING & PREPROCESSING (extraction et nettoyage du texte).

Fonction principale : preprocess_documents()
Fonction de nettoyage d'une page : clean_text()

Défauts réellement constatés dans le texte brut extrait par PyMuPDF :
  - espaces multiples, espaces en fin de ligne et lignes vides ;
  - mots coupés en fin de ligne par un trait d'union ("Abas-\\nsiya") ;
  - caractères d'icônes de la zone Unicode privée (ex. U+F051) sans signification ;
  - crédits photo isolés ("© R. Todd Nielsen") qui n'apportent aucune information ;
  - numéros de page seuls sur une ligne ("2", "3"...).
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

from src.document_loader import LoadedDocument

logger = logging.getLogger(__name__)

# Une page qui contient moins de caractères que ce seuil après nettoyage est considérée vide.
MIN_PAGE_CHARS = 30

_PRIVATE_USE = re.compile(r"[-]")         # glyphes d'icônes
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")            # "Abas-\nsiya" -> "Abassiya"
_PHOTO_CREDIT = re.compile(r"^\s*©.*$", re.MULTILINE)  # "© Steven Morse"
_PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$", re.MULTILINE)
_SPACES = re.compile(r"[ \t ]+")


@dataclass
class CleanPage:
    """Texte nettoyé d'une page, avec la référence de son document d'origine."""
    source: str        # nom du fichier, ex. "tunisia.pdf"
    page_number: int
    text: str
    raw_chars: int     # longueur avant nettoyage (pour le rapport de qualité)


def clean_text(text: str) -> str:
    """Nettoie le texte brut d'une page et retourne un texte sur une seule ligne logique."""
    text = unicodedata.normalize("NFKC", text)   # ligatures (ﬁ -> fi), espaces spéciaux
    text = _PRIVATE_USE.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _PHOTO_CREDIT.sub("", text)
    text = _PAGE_NUMBER.sub("", text)
    # Les retours à la ligne du PDF ne sont que de la mise en page : on les remplace par des espaces.
    text = text.replace("\n", " ")
    text = _SPACES.sub(" ", text)
    return text.strip()


def preprocess_documents(documents: list[LoadedDocument]) -> list[CleanPage]:
    """ÉTAPE 2 — PARSING & PREPROCESSING : nettoie chaque page et écarte les pages vides.

    Le numéro de page d'origine est conservé pour pouvoir citer la page dans les réponses.
    """
    pages: list[CleanPage] = []
    for doc in documents:
        kept = 0
        for raw in doc.pages:
            cleaned = clean_text(raw.text)
            if len(cleaned) < MIN_PAGE_CHARS:
                logger.warning("Page vide ou sans texte exploitable ignorée : %s p.%d",
                               doc.name, raw.page_number)
                continue
            pages.append(CleanPage(doc.name, raw.page_number, cleaned, len(raw.text)))
            kept += 1
        if kept == 0:
            logger.error("Document sans aucun texte exploitable (scanné ?) : %s", doc.name)
    return pages


if __name__ == "__main__":
    # Vérification de l'étape 2 : python -m src.preprocessing
    from src.document_loader import load_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    documents = load_documents()
    pages = preprocess_documents(documents)
    raw_total = sum(p.raw_chars for p in pages)
    clean_total = sum(len(p.text) for p in pages)
    total_pages = sum(d.num_pages for d in documents)
    print(f"\nPages conservées : {len(pages)} / {total_pages} "
          f"({total_pages - len(pages)} page(s) vide(s) écartée(s))")
    print(f"Caractères : {raw_total} avant nettoyage -> {clean_total} après "
          f"({raw_total - clean_total} supprimés)")

    # Avant / après sur la première page du document AIA (crédits photo, espaces, sauts de ligne)
    doc = next(d for d in documents if d.name == "Tunisia-10-21.pdf")
    print(f"\n--- AVANT nettoyage ({doc.name}, page 1) ---")
    print(repr(doc.pages[0].text[:400]))
    print(f"\n--- APRÈS nettoyage ({doc.name}, page 1) ---")
    print(clean_text(doc.pages[0].text)[:400])
