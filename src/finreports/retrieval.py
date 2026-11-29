"""Recherche des passages pertinents (le "R" de RAG).

Deux moteurs, même interface :
  - TfidfRetriever : recherche par mots-clés (TF-IDF), sans modèle ni internet.
    Sert de base de comparaison et permet de faire tourner la démo partout.
  - EmbeddingRetriever : recherche sémantique avec des embeddings (modèle
    IBM Granite via watsonx, ou modèle local via Ollama) stockés dans Chroma,
    comme dans le TP QA Bot du cours IBM.

Dans les deux cas, la recherche est TOUJOURS filtrée par société et par
exercice : on ne mélange jamais les rapports.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from .documents import Passage


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


@dataclass
class Hit:
    passage: Passage
    score: float


class TfidfRetriever:
    """Recherche lexicale (TF-IDF + similarité cosinus), filtrée par société."""

    def __init__(self, passages: list[Passage]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.passages = passages
        self.vectorizer = TfidfVectorizer(preprocessor=_normalize, ngram_range=(1, 2),
                                          min_df=1, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([p.text for p in passages])

    def search(self, query: str, company: str, fiscal_year: int, k: int = 4) -> list[Hit]:
        from sklearn.metrics.pairwise import cosine_similarity

        allowed = [i for i, p in enumerate(self.passages)
                   if p.company == company and p.fiscal_year == fiscal_year]
        if not allowed:
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix[allowed]).ravel()
        ranked = sorted(zip(allowed, scores), key=lambda t: t[1], reverse=True)[:k]
        return [Hit(self.passages[i], float(s)) for i, s in ranked if s > 0]


class EmbeddingRetriever:
    """Recherche sémantique : embeddings + base vectorielle Chroma (filtre par métadonnées).

    La base est enregistrée dans `persist_dir` : les passages ne sont transformés
    en vecteurs qu'une seule fois (supprimer le dossier pour reconstruire)."""

    def __init__(self, passages: list[Passage], embeddings, persist_dir: str | None = None):
        try:
            from langchain_chroma import Chroma
        except ImportError:
            from langchain_community.vectorstores import Chroma
        from langchain_core.documents import Document

        from pathlib import Path

        if persist_dir and Path(persist_dir).exists() and any(Path(persist_dir).iterdir()):
            self.store = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
            return
        documents = [Document(page_content=p.text, metadata={
            "company": p.company, "fiscal_year": p.fiscal_year, "source_file": p.source_file,
            "page": p.page, "half": p.half}) for p in passages]
        self.store = Chroma.from_documents(documents, embeddings, persist_directory=persist_dir)

    def search(self, query: str, company: str, fiscal_year: int, k: int = 4) -> list[Hit]:
        results = self.store.similarity_search_with_relevance_scores(
            query, k=k, filter={"$and": [{"company": company}, {"fiscal_year": fiscal_year}]})
        hits = []
        for doc, score in results:
            m = doc.metadata
            hits.append(Hit(Passage(m["company"], m["fiscal_year"], m["source_file"], m["page"],
                                    m["half"], doc.page_content), float(score)))
        return hits
