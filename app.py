"""Interface Streamlit de l'assistant RAG « Tourisme en Tunisie ».

Lancement : streamlit run app.py

- Vue principale : question, bouton « Poser la question », réponse, sources (document +
  page) et historique de la session.
- Barre latérale : gestion du corpus (documents, formats, état de l'index),
  réglages (Top-K, seuil de refus) et activation du mode diagnostic.
- Mode diagnostic : texte extrait, chunks et métadonnées, statistiques de l'index,
  Top-K chunks de la dernière question avec leurs scores et le prompt envoyé au LLM.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.chunking import create_chunks
from src.document_loader import load_documents
from src.embeddings import generate_embeddings
from src.preprocessing import clean_text, preprocess_documents
from src.rag_pipeline import RAGAnswer, generate_answer
from src.vector_store import build_vector_store, get_collection, get_index_stats

st.set_page_config(page_title="Assistant RAG — Tourisme en Tunisie", page_icon="🏛️", layout="wide")


# ---------- Données du corpus (mises en cache : calculées une seule fois) ----------
@st.cache_resource(show_spinner="Chargement du corpus...")
def load_corpus():
    documents = load_documents()
    pages = preprocess_documents(documents)
    chunks = create_chunks(pages)
    return documents, pages, chunks


def index_stats() -> dict | None:
    collection = get_collection()
    return get_index_stats(collection) if collection is not None and collection.count() else None


def rebuild_index(chunks) -> None:
    with st.spinner(f"Calcul des embeddings ({config.EMBEDDING_MODEL}) et indexation..."):
        vectors = generate_embeddings([c.text for c in chunks])
        build_vector_store(chunks, vectors)


# ---------- État de la session ----------
if "history" not in st.session_state:
    st.session_state.history: list[RAGAnswer] = []

try:
    documents, pages, chunks = load_corpus()
except Exception as exc:
    st.error(f"Impossible de charger le corpus : {exc}")
    st.stop()

# ---------- Barre latérale : corpus et réglages ----------
with st.sidebar:
    st.header("📚 Corpus")
    st.dataframe(
        pd.DataFrame([{"Document": d.name, "Format": d.file_format, "Pages": d.num_pages}
                      for d in documents]),
        hide_index=True, width="stretch",
    )
    stats = index_stats()
    if stats:
        st.success(f"Index prêt : {stats['vector_count']} vecteurs · dimension {stats['dimension']}")
        if stats["vector_count"] != len(chunks):
            st.warning(f"L'index ({stats['vector_count']}) ne correspond pas aux "
                       f"{len(chunks)} chunks actuels : reconstruisez-le.")
    else:
        st.error("Index non construit.")
    if st.button("🔄 (Re)construire l'index", width="stretch"):
        try:
            rebuild_index(chunks)
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    st.header("⚙️ Réglages")
    top_k = st.slider("Top-K (chunks récupérés)", 1, 10, config.TOP_K)
    min_relevance = st.slider("Seuil de refus (score minimal)", 0.0, 1.0,
                              config.MIN_RELEVANCE, 0.01)
    diagnostic = st.toggle("🔍 Mode diagnostic", value=False)
    st.caption(f"LLM : `{config.LLM_MODEL}` · Embeddings : `{config.EMBEDDING_MODEL}` (Ollama, local)")
    if st.button("🗑️ Effacer l'historique", width="stretch"):
        st.session_state.history = []
        st.rerun()

# ---------- Vue principale ----------
st.title("🏛️ Assistant documentaire — Tourisme en Tunisie")
st.markdown(
    "Posez une question sur le tourisme en Tunisie : sites archéologiques, histoire, villes, "
    "conseils pratiques. Les réponses sont générées **uniquement** à partir des documents du "
    "corpus (RAG), avec leurs sources et leurs pages. Si l'information est absente, "
    "l'assistant le signale au lieu d'inventer."
)


def render_answer(result: RAGAnswer) -> None:
    """Affiche une réponse : texte, sources citées ou refus."""
    if result.refused:
        st.warning(f"**{result.answer}**\n\nRaison : {result.refusal_reason}. Aucune source n'est citée.")
        return
    st.markdown(result.answer)
    st.markdown("**Sources :**")
    for s in result.sources:
        st.markdown(f"- `[{s['ref']}]` **{s['source']}**, page {s['page']} "
                    f"(score {s['score']:.3f})")


with st.form("ask", clear_on_submit=True):
    question = st.text_input("Votre question", placeholder="Ex. When was the Great Mosque of Kairouan built?")
    asked = st.form_submit_button("Poser la question", type="primary")

if asked and question.strip():
    if not index_stats():
        st.error("L'index n'est pas construit : cliquez sur « (Re)construire l'index » dans la barre latérale.")
    else:
        with st.spinner("Recherche des passages et génération de la réponse..."):
            try:
                st.session_state.history.append(
                    generate_answer(question.strip(), top_k=top_k, min_relevance=min_relevance))
            except Exception as exc:
                st.error(f"Erreur : {exc}")

# Historique (la plus récente en premier)
if st.session_state.history:
    st.subheader("💬 Conversation")
    for result in reversed(st.session_state.history):
        with st.chat_message("user"):
            st.markdown(result.question)
        with st.chat_message("assistant"):
            render_answer(result)

# ---------- Mode diagnostic ----------
if diagnostic:
    st.divider()
    st.header("🔍 Mode diagnostic")
    tab_text, tab_chunks, tab_index, tab_retrieval = st.tabs(
        ["1-2. Texte extrait", "3. Chunks & métadonnées", "4-5. Embeddings & index",
         "6-7. Top-K & prompt"])

    with tab_text:
        doc = st.selectbox("Document", documents, format_func=lambda d: d.name)
        page_no = st.number_input("Page", 1, doc.num_pages, 1)
        raw = doc.pages[page_no - 1].text
        col_raw, col_clean = st.columns(2)
        col_raw.markdown("**Texte brut (PyMuPDF)**")
        col_raw.code(raw or "(page vide)", language=None, wrap_lines=True)
        col_clean.markdown("**Texte après prétraitement**")
        col_clean.code(clean_text(raw) or "(page vide)", language=None, wrap_lines=True)
        st.caption(f"{len(pages)} pages conservées sur {sum(d.num_pages for d in documents)}.")

    with tab_chunks:
        st.metric("Nombre de chunks", len(chunks))
        st.caption(f"chunk_size = {config.CHUNK_SIZE} caractères · chunk_overlap = {config.CHUNK_OVERLAP} caractères")
        df = pd.DataFrame([{"chunk_id": c.chunk_id, **c.metadata, "texte": c.text} for c in chunks])
        source_filter = st.multiselect("Filtrer par document", sorted(df["source"].unique()))
        st.dataframe(df[df["source"].isin(source_filter)] if source_filter else df,
                     hide_index=True, width="stretch")

    with tab_index:
        stats = index_stats()
        if stats:
            c1, c2, c3 = st.columns(3)
            c1.metric("Vecteurs indexés", stats["vector_count"])
            c2.metric("Dimension des embeddings", stats["dimension"])
            c3.metric("Modèle d'embedding", config.EMBEDDING_MODEL)
            st.json(stats)
        else:
            st.info("Index non construit.")

    with tab_retrieval:
        if not st.session_state.history:
            st.info("Posez une question pour voir les chunks récupérés.")
        else:
            last = st.session_state.history[-1]
            st.markdown(f"**Question :** {last.question}")
            for i, c in enumerate(last.retrieved, start=1):
                with st.expander(f"[{i}] score = {c.score:.4f} · {c.source} · page {c.page}", expanded=True):
                    st.caption(c.chunk_id)
                    st.write(c.text)
            if last.prompt:
                with st.expander("Prompt envoyé au LLM (étape 7)"):
                    for m in last.prompt:
                        st.markdown(f"**{m['role']}**")
                        st.code(m["content"], language=None, wrap_lines=True)
            else:
                st.caption("Aucun prompt envoyé : refus avant l'appel au LLM (score sous le seuil).")
