"""Tests unitaires (sans Ollama) : python -m pytest tests -q"""
from src.chunking import create_chunks
from src.preprocessing import CleanPage, clean_text
from src.rag_pipeline import extract_cited_sources
from src.retrieval import RetrievedChunk


def test_clean_text_removes_artifacts():
    raw = "Tunisia\n© R. Todd Nielsen\nAl-\nAbassiya  palace\n12\n"
    assert clean_text(raw) == "Tunisia AlAbassiya palace"


def test_chunks_keep_metadata():
    page = CleanPage("doc.pdf", 3, "word " * 400, 2000)
    chunks = create_chunks([page], chunk_size=800, chunk_overlap=150)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "doc.pdf" and c.metadata["page"] == 3 for c in chunks)
    assert chunks[0].chunk_id == "doc.pdf_p3_c0"


def test_citations_out_of_range_are_ignored():
    chunks = [RetrievedChunk("a", "t", "a.pdf", 1, 0.8), RetrievedChunk("b", "t", "b.pdf", 2, 0.7)]
    sources = extract_cited_sources("Fact [2]. Invented [9].", chunks)
    assert [(s["source"], s["page"]) for s in sources] == [("b.pdf", 2)]
