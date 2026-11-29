"""Chargement des données de la démo, partagé par la ligne de commande et l'interface Gradio.

Variables d'environnement :
    LLM_PROVIDER = none | ollama | watsonx   (défaut : none -> réponse par modèle de texte)
    RETRIEVER    = auto | tfidf               (auto : embeddings si un fournisseur est configuré)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .documents import load_passages, report_passages, save_passages
from .extract_rules import load_document_map
from .llm import get_embeddings, get_llm, load_env_file
from .qa import DEFAULT_QUESTION, Answer, answer_question
from .retrieval import EmbeddingRetriever, TfidfRetriever

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"


@dataclass
class Resources:
    extraction: pd.DataFrame
    controls: pd.DataFrame
    reports: dict[str, dict]          # société -> entrée de la carte des états
    retriever: object
    retriever_name: str
    llm: object
    notes: list[str]


@lru_cache(maxsize=1)
def resources() -> Resources:
    load_env_file()
    notes = []
    extraction_path = PROCESSED / "extraction_regles.csv"
    if not extraction_path.exists():
        raise SystemExit("Lancer d'abord : python -m finreports.cli extract")
    extraction = pd.read_csv(extraction_path)
    controls_path = PROCESSED / "controles.csv"
    controls = pd.read_csv(controls_path) if controls_path.exists() else pd.DataFrame()
    reports = {r["company"]: r for r in load_document_map(DATA / "document_map.json")}

    passages_path = PROCESSED / "passages.jsonl"
    if passages_path.exists():
        passages = load_passages(passages_path)
    else:
        passages = [p for r in reports.values()
                    for p in report_passages(DATA / "raw" / r["file"], r["company"], int(r["fiscal_year"]))]
        save_passages(passages, passages_path)

    retriever, retriever_name = None, "TF-IDF (mots-clés)"
    if os.getenv("RETRIEVER", "auto") != "tfidf":
        try:
            embeddings = get_embeddings()
            if embeddings is not None:
                retriever = EmbeddingRetriever(passages, embeddings, str(PROCESSED / "chroma"))
                retriever_name = f"embeddings ({os.getenv('LLM_PROVIDER')}) + Chroma"
        except Exception as exc:
            notes.append(f"Embeddings indisponibles ({exc}) : recherche TF-IDF utilisée.")
    if retriever is None:
        retriever = TfidfRetriever(passages)

    try:
        llm = get_llm()
    except Exception as exc:
        llm = None
        notes.append(f"LLM indisponible ({exc}) : réponse par modèle de texte.")
    return Resources(extraction, controls, reports, retriever, retriever_name, llm, notes)


def ask(company: str, question: str | None = None) -> Answer:
    res = resources()
    if company not in res.reports:
        raise SystemExit(f"Société inconnue : {company}. Choix : {', '.join(res.reports)}")
    answer = answer_question(company, int(res.reports[company]["fiscal_year"]), res.extraction,
                             res.retriever, res.llm, question or DEFAULT_QUESTION,
                             controls=res.controls)
    answer.warnings = res.notes + answer.warnings
    return answer
