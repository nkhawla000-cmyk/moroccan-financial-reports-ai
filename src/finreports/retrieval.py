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

import hashlib
import json
import shutil
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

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
    en vecteurs qu'une seule fois. Les vecteurs sont créés par petits lots (un
    modèle local sur CPU supporte mal 1 000 textes d'un coup) et un fichier
    témoin n'est écrit qu'à la fin : une base incomplète (construction
    interrompue) ou construite avec d'autres passages est reconstruite."""

    COLLECTION = "passages"
    MARKER = "index_complet.json"

    def __init__(self, passages: list[Passage], embeddings, persist_dir: str | None = None,
                 batch_size: int = 16, progress=print):
        try:
            from langchain_chroma import Chroma
        except ImportError:
            from langchain_community.vectorstores import Chroma

        model = getattr(embeddings, "model", None) or getattr(embeddings, "model_id", None) or ""
        signature = {"modele": str(model), "passages": len(passages),
                     "empreinte": _fingerprint(passages)}
        folder = Path(persist_dir) if persist_dir else None
        marker = folder / self.MARKER if folder else None

        def open_store():
            return Chroma(collection_name=self.COLLECTION, embedding_function=embeddings,
                          persist_directory=persist_dir,
                          collection_metadata={"hnsw:space": "cosine"})

        if marker is not None and marker.exists() and _read_json(marker) == signature:
            self.store = open_store()
            return
        if folder is not None and folder.exists():
            shutil.rmtree(folder)          # base incomplète ou obsolète : on repart de zéro
        self.store = open_store()
        self._add_in_batches(passages, batch_size, progress)
        if marker is not None:
            folder.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(signature, ensure_ascii=False), encoding="utf-8")

    def _add_in_batches(self, passages: list[Passage], batch_size: int, progress) -> None:
        from langchain_core.documents import Document

        total = len(passages)
        progress(f"Création des vecteurs : {total} passages (une seule fois, quelques minutes)…")
        for start in range(0, total, batch_size):
            batch = passages[start:start + batch_size]
            documents = [Document(page_content=p.text, metadata={
                "company": p.company, "fiscal_year": p.fiscal_year, "source_file": p.source_file,
                "page": p.page, "half": p.half}) for p in batch]
            ids = [f"p{start + i}" for i in range(len(batch))]
            for attempt in (1, 2):
                try:
                    self.store.add_documents(documents, ids=ids)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5)          # laisse au serveur local le temps de redémarrer
            done = start + len(batch)
            if done == total or (done // batch_size) % 10 == 0:
                progress(f"  {done}/{total} passages")

    def search(self, query: str, company: str, fiscal_year: int, k: int = 4) -> list[Hit]:
        results = self.store.similarity_search_with_score(
            query, k=k, filter={"$and": [{"company": company}, {"fiscal_year": fiscal_year}]})
        hits = []
        for doc, distance in results:
            m = doc.metadata
            hits.append(Hit(Passage(m["company"], m["fiscal_year"], m["source_file"], m["page"],
                                    m["half"], doc.page_content), 1.0 - float(distance)))
        return hits


def _fingerprint(passages: list[Passage]) -> str:
    digest = hashlib.sha256()
    for p in passages:
        digest.update(f"{p.company}|{p.fiscal_year}|{p.page}|{p.half}|{p.text}\n".encode("utf-8"))
    return digest.hexdigest()[:16]


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
