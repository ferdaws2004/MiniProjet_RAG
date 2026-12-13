"""Évaluation : exécution réelle des 5 tests T1 à T5 de la fiche-réponse.

Fonction principale : run_evaluation()
Lancement : python -m src.evaluation

Chaque réponse attendue a été vérifiée dans les PDF (document et page indiqués).
Les réponses générées sont celles du pipeline au moment de l'exécution : elles sont
enregistrées telles quelles dans results/evaluation_results.md et .json.
"""
from __future__ import annotations

import json
from datetime import datetime

from config import BASE_DIR, LLM_MODEL, MIN_RELEVANCE, TOP_K
from src.rag_pipeline import generate_answer

TESTS = [
    {"id": "T1", "type": "explicite",
     "question": "What is the currency of Tunisia?",
     "expected": "The Tunisian dinar (tunisia.pdf, p. 2: 'Currency Tunisian dinar').",
     "expected_sources": [("tunisia.pdf", 2)]},
    {"id": "T2", "type": "explicite",
     "question": "When was the Great Mosque of Kairouan built?",
     "expected": "In AD 670 (Study-Trip p. 2); the original was destroyed and most of what "
                 "stands today was built by the Aghlabids in the 9th century (Study-Trip p. 4).",
     "expected_sources": [("Study-Trip-Tunisia-3-13-Mar-2020.pdf", 2),
                          ("Study-Trip-Tunisia-3-13-Mar-2020.pdf", 4)]},
    {"id": "T3", "type": "multi-passages",
     "question": "What do the documents say about the amphitheatre of El Jem?",
     "expected": "3rd-century AD Roman amphitheatre with about 30,000 seats, UNESCO World Heritage "
                 "Site, nearby museum with mosaics (Tunisia-10-21 p. 3 and p. 5); largest Roman "
                 "amphitheatre in North Africa (Study-Trip p. 5); one of the largest and "
                 "best-preserved in the world (tunisia.pdf p. 3).",
     "expected_sources": [("Tunisia-10-21.pdf", 3), ("Tunisia-10-21.pdf", 5),
                          ("Study-Trip-Tunisia-3-13-Mar-2020.pdf", 5), ("tunisia.pdf", 3)]},
    {"id": "T4", "type": "reformulation",
     "question": "Which number should I dial to get medical emergency help in Tunisia?",
     "expected": "190 (ambulance). The source says 'Emergency 197 police · 190 ambulance' "
                 "(tunisia.pdf, p. 2): the words 'dial' and 'medical help' do not appear.",
     "expected_sources": [("tunisia.pdf", 2)]},
    {"id": "T5", "type": "absente",
     "question": "How much does a train ticket from Tunis to Sousse cost?",
     "expected": "Refus attendu : le mot 'train' n'apparaît dans aucun document du corpus.",
     "expected_sources": []},
]


def run_evaluation() -> list[dict]:
    """Exécute T1 à T5 et retourne, pour chaque test, la réponse et les sources obtenues."""
    results = []
    for test in TESTS:
        print(f"{test['id']} : {test['question']}")
        r = generate_answer(test["question"])
        retrieved = [(c.source, c.page) for c in r.retrieved]
        cited = [(s["source"], s["page"]) for s in r.sources]
        expected = set(test["expected_sources"])
        results.append({
            **{k: test[k] for k in ("id", "type", "question", "expected")},
            "generated": r.answer,
            "refused": r.refused,
            "refusal_reason": r.refusal_reason,
            "retrieved": [f"{s} p.{p} (score {c.score:.3f})"
                          for (s, p), c in zip(retrieved, r.retrieved)],
            "cited": [f"{s} p.{p}" for s, p in cited],
            # Indicateurs automatiques, à confirmer en relisant la réponse
            "expected_in_topk": sorted(f"{s} p.{p}" for s, p in expected & set(retrieved)),
            "citations_all_expected": bool(cited) and set(cited) <= expected,
        })
    return results


def save_results(results: list[dict]) -> None:
    out_dir = BASE_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "evaluation_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Résultats d'évaluation — {datetime.now():%Y-%m-%d %H:%M}",
             f"LLM : {LLM_MODEL} · Top-K : {TOP_K} · seuil : {MIN_RELEVANCE}", ""]
    for r in results:
        lines += [f"## {r['id']} ({r['type']})",
                  f"- **Question :** {r['question']}",
                  f"- **Réponse attendue :** {r['expected']}",
                  f"- **Réponse générée :** {r['generated']}",
                  f"- **Refus :** {'oui — ' + r['refusal_reason'] if r['refused'] else 'non'}",
                  f"- **Top-K récupérés :** {'; '.join(r['retrieved'])}",
                  f"- **Sources citées :** {', '.join(r['cited']) or 'aucune'}",
                  f"- **Passages attendus présents dans le Top-K :** {', '.join(r['expected_in_topk']) or 'aucun'}",
                  ""]
    (out_dir / "evaluation_results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = run_evaluation()
    save_results(res)
    print("\n" + (BASE_DIR / "results" / "evaluation_results.md").read_text(encoding="utf-8"))
