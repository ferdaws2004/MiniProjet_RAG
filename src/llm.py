"""Appel du LLM local (Ollama) utilisé à l'étape 8.

Fonction principale : call_llm()
"""
from __future__ import annotations

import ollama

from config import LLM_MODEL, LLM_TEMPERATURE, OLLAMA_BASE_URL


def call_llm(messages: list[dict], model: str = LLM_MODEL) -> str:
    """Envoie les messages au LLM via Ollama et retourne le texte de la réponse."""
    client = ollama.Client(host=OLLAMA_BASE_URL)
    try:
        response = client.chat(model=model, messages=messages,
                               options={"temperature": LLM_TEMPERATURE})
    except ollama.ResponseError as exc:
        raise RuntimeError(f"Erreur Ollama avec le modèle '{model}' : {exc.error}. "
                           f"Si le modèle manque : ollama pull {model}") from exc
    except Exception as exc:  # serveur arrêté, connexion refusée...
        raise ConnectionError(f"Ollama ne répond pas sur {OLLAMA_BASE_URL} : {exc}") from exc
    return response.message.content.strip()
