"""Extraction assistée par LLM, testée avec un faux LLM (pas besoin de modèle ni d'internet).

Le faux LLM répond comme le ferait un modèle parfait. On vérifie la plomberie :
numéros de lignes -> mêmes montants que la méthode par règles, method = "llm",
et refus propre d'une réponse invalide.
"""

import re
from pathlib import Path

import pytest

from finreports.extract_llm import extract_report_llm
from finreports.extract_rules import _matches, extract_report, load_document_map
from finreports.indicators import INDICATORS
from finreports.llm import FakeLLM

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = load_document_map(ROOT / "data" / "document_map.json")
needs_pdf = pytest.mark.skipif(not (RAW / REPORTS[0]["file"]).exists(),
                               reason="PDF non téléchargé (voir data/raw/README.md)")


def perfect_llm(system: str, user: str) -> str:
    lines = dict(re.findall(r"^(\d+): (.*)$", user, flags=re.MULTILINE))
    wanted = re.findall(r"^- ([A-Z_]+) :", user, flags=re.MULTILINE)
    answer = {}
    for code in wanted:
        answer[code] = None
        for pattern in INDICATORS[code].label_patterns:
            hit = next((int(n) for n, label in lines.items() if _matches(INDICATORS[code], label) == pattern), None)
            if hit is not None:
                answer[code] = hit
                break
    import json
    return json.dumps(answer)


@needs_pdf
@pytest.mark.parametrize("report", REPORTS, ids=[r["company"] for r in REPORTS])
def test_llm_parfait_retrouve_les_memes_valeurs_que_les_regles(report):
    # Jet Contractors couvre le cas d'un compte de résultat sur deux pages (61 et 62).
    rules = {(v.indicator, v.fiscal_year): v.value_mad for v in extract_report(report, RAW).values}
    result = extract_report_llm(report, RAW, FakeLLM(perfect_llm))
    llm = {(v.indicator, v.fiscal_year): v.value_mad for v in result.values}
    assert llm == rules
    assert {v.method.value for v in result.values} == {"llm"}


@needs_pdf
def test_reponse_invalide_ne_produit_aucune_valeur():
    result = extract_report_llm(REPORTS[0], RAW, FakeLLM("je ne sais pas"))
    assert result.values == []
    assert any("illisible" in d for d in result.diagnostics)
