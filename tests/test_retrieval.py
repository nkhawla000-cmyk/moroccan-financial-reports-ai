"""Index d'embeddings : construction par lots et reconstruction d'un index incomplet.

Chroma et le modèle d'embeddings sont remplacés par des doublures : le test
porte sur la logique du projet, pas sur les bibliothèques."""

import sys
import types
from dataclasses import dataclass

import pytest

from finreports.documents import Passage
from finreports.retrieval import EmbeddingRetriever


@dataclass
class Document:
    page_content: str
    metadata: dict


class FakeChroma:
    stores: dict = {}

    def __init__(self, collection_name, embedding_function, persist_directory=None, collection_metadata=None):
        self.docs = FakeChroma.stores.setdefault(persist_directory, {})
        self.embeddings = embedding_function

    def add_documents(self, documents, ids):
        self.embeddings.calls.append(len(documents))
        if self.embeddings.fail_once:
            self.embeddings.fail_once = False
            raise ConnectionError("connection reset by peer")
        self.docs.update(zip(ids, documents))

    def similarity_search_with_score(self, query, k, filter):
        wanted = {list(c)[0]: list(c.values())[0] for c in filter["$and"]}
        found = [d for d in self.docs.values()
                 if all(d.metadata[key] == value for key, value in wanted.items())]
        return [(d, 0.25) for d in found[:k]]


class FakeEmbeddings:
    model = "fake-embed"

    def __init__(self, fail_once=False):
        self.calls, self.fail_once = [], fail_once


@pytest.fixture
def fake_libs(monkeypatch):
    FakeChroma.stores = {}
    monkeypatch.setitem(sys.modules, "langchain_chroma", types.SimpleNamespace(Chroma=FakeChroma))
    monkeypatch.setitem(sys.modules, "langchain_core.documents", types.SimpleNamespace(Document=Document))
    monkeypatch.setattr("finreports.retrieval.time.sleep", lambda s: None)


def _passages(n=40):
    return [Passage("ACME" if i % 2 else "AUTRE", 2025, "x.pdf", i, "gauche", f"texte {i}") for i in range(n)]


def test_construction_par_lots_puis_reutilisation(fake_libs, tmp_path):
    folder = tmp_path / "chroma"
    emb = FakeEmbeddings()
    retriever = EmbeddingRetriever(_passages(), emb, str(folder), batch_size=16, progress=lambda m: None)
    assert emb.calls == [16, 16, 8]                      # jamais tout d'un coup
    assert (folder / EmbeddingRetriever.MARKER).exists()
    hits = retriever.search("q", "ACME", 2025, k=3)
    assert len(hits) == 3 and all(h.passage.company == "ACME" for h in hits)
    assert hits[0].score == pytest.approx(0.75)

    emb2 = FakeEmbeddings()
    EmbeddingRetriever(_passages(), emb2, str(folder), progress=lambda m: None)
    assert emb2.calls == []                              # index complet : rien à recalculer


def test_index_incomplet_reconstruit(fake_libs, tmp_path):
    folder = tmp_path / "chroma"
    folder.mkdir()
    (folder / "chroma.sqlite3").write_text("reste d'une construction interrompue")
    emb = FakeEmbeddings()
    EmbeddingRetriever(_passages(), emb, str(folder), batch_size=16, progress=lambda m: None)
    assert not (folder / "chroma.sqlite3").exists()      # pas de témoin -> on repart de zéro
    assert sum(emb.calls) == 40

    emb2 = FakeEmbeddings()
    EmbeddingRetriever(_passages(30), emb2, str(folder), batch_size=16, progress=lambda m: None)
    assert sum(emb2.calls) == 30                         # passages différents -> reconstruit


def test_lot_rejoue_une_fois_si_le_serveur_coupe(fake_libs, tmp_path):
    emb = FakeEmbeddings(fail_once=True)
    EmbeddingRetriever(_passages(20), emb, str(tmp_path / "chroma"), batch_size=16, progress=lambda m: None)
    assert emb.calls == [16, 16, 4]
