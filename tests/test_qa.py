"""Tests de la question de démonstration : le LLM ne doit écrire aucun chiffre."""

import pandas as pd
import pytest

from finreports.documents import Passage
from finreports.llm import FakeLLM
from finreports.qa import (_user_prompt, answer_question, build_facts, check_draft, fill, fmt_mad,
                           fmt_pct, mask_numbers)
from finreports.retrieval import TfidfRetriever


def _extraction():
    rows = []
    for year, ca, rex, rn, cp, tp in [(2025, 1200e6, 180e6, 90e6, 400e6, 2000e6),
                                      (2024, 1000e6, 120e6, 60e6, 350e6, 1800e6)]:
        for code, value in [("CA", ca), ("REX", rex), ("RN", rn), ("CP", cp), ("TOTAL_PASSIF", tp)]:
            rows.append({"company": "ACME", "fiscal_year": year, "indicator": code, "value_mad": value,
                         "source_file": "acme.pdf", "page": 10, "control_status": "ok"})
    return pd.DataFrame(rows)


def _retriever():
    text = ("Le chiffre d'affaires progresse grâce à la livraison de nouveaux chantiers "
            "et à une meilleure absorption des charges fixes. ") * 3
    return TfidfRetriever([Passage("ACME", 2025, "acme.pdf", 5, "gauche", text),
                           Passage("AUTRE", 2025, "autre.pdf", 5, "gauche", text)])


def test_formats_francais():
    assert fmt_mad(15_165_454_000) == "15 165,5 M MAD"
    assert fmt_pct(0.366, signed=True) == "+36,6 %"
    assert fmt_pct(0.129) == "12,9 %"


def test_faits_calcules():
    facts = build_facts(_extraction(), "ACME", 2025)
    assert facts["VAR_CA_ACME_2025"].value == pytest.approx(0.2)
    assert facts["MARGE_EXPL_ACME_2025"].value == pytest.approx(0.15)
    assert facts["RATIO_CP_ACME_2025"].value == pytest.approx(0.2)
    assert facts["MARGE_EXPL_ACME_2025"].source.startswith("calcul")


def test_verification_refuse_les_chiffres_ecrits_a_la_main():
    facts = build_facts(_extraction(), "ACME", 2025)
    assert check_draft("Le CA atteint {CA_ACME_2025} en 2025 [P1].", facts, 1) == []
    assert any("chiffres" in p for p in check_draft("Le CA atteint 1 200 M MAD {CA_ACME_2025}.", facts, 1))
    assert any("inconnus" in p for p in check_draft("Le CA atteint {CA_ACME_2030}.", facts, 1))
    assert any("passages" in p for p in check_draft("Le CA atteint {CA_ACME_2025} [P3].", facts, 1))


def test_remplacement_des_identifiants():
    facts = build_facts(_extraction(), "ACME", 2025)
    assert fill("CA : {CA_ACME_2025} ({VAR_CA_ACME_2025})", facts) == "CA : 1 200,0 M MAD (+20,0 %)"


def test_reponse_llm_acceptee_et_filtree_par_societe():
    llm = FakeLLM("En 2025, le CA atteint {CA_ACME_2025} ({VAR_CA_ACME_2025}), grâce à de nouveaux chantiers [P1].")
    answer = answer_question("ACME", 2025, _extraction(), _retriever(), llm)
    assert answer.mode.startswith("LLM")
    assert "1 200,0 M MAD" in answer.text and "+20,0 %" in answer.text
    assert all(h.passage.company == "ACME" for h in answer.passages)
    assert [f.fact_id for f in answer.facts] == ["CA_ACME_2025", "VAR_CA_ACME_2025"]


def test_reponse_llm_refusee_deux_fois_donne_le_modele_de_texte():
    llm = FakeLLM("Le CA atteint 1,2 milliard de dirhams [P1].")
    answer = answer_question("ACME", 2025, _extraction(), _retriever(), llm)
    assert len(llm.calls) == 2                      # une seconde chance, pas plus
    assert answer.mode == "modèle de texte (réponse du LLM refusée)"
    assert "1 200,0 M MAD" in answer.text
    assert any("refusée" in w for w in answer.warnings)


def test_sans_llm():
    answer = answer_question("ACME", 2025, _extraction(), _retriever(), None)
    assert answer.mode == "modèle de texte (sans LLM)"
    assert "{" not in answer.text


def test_le_prompt_ne_contient_aucune_valeur():
    facts = build_facts(_extraction(), "ACME", 2025)
    hits = _retriever().search("chiffre d'affaires", "ACME", 2025)
    hits[0].passage.text = "Le chiffre d'affaires atteint 1 200 MMAD en 2025, soit +20,0 % sur un an."
    prompt = _user_prompt("Question ?", "ACME", 2025, facts, hits)
    assert "{CA_ACME_2025} : Chiffre d'affaires 2025 (en hausse par rapport à 2024)" in prompt
    assert "{VAR_CA_ACME_2025} : Variation du chiffre d'affaires 2024→2025 (hausse)" in prompt
    assert "[chiffre] MMAD en 2025, soit [chiffre] sur un an" in prompt
    for value in ("1 200", "20,0", "15,0", "M MAD"):
        assert value not in prompt


def test_masquage_des_nombres_sauf_les_annees():
    text = "En 2025, le CA atteint 11 931,2 MMAD (+57,1 % par rapport à 2024), le 1er semestre."
    assert mask_numbers(text) == ("En 2025, le CA atteint [chiffre] MMAD ([chiffre] par rapport à 2024), "
                                  "le [chiffre] semestre.")


def test_verification_refuse_le_masque_recopie():
    facts = build_facts(_extraction(), "ACME", 2025)
    assert any("[chiffre]" in p for p in check_draft("Le CA atteint {CA_ACME_2025}, soit [chiffre] MMAD.", facts, 1))


def test_identifiants_mal_ecrits_corriges_sans_toucher_aux_chiffres():
    llm = FakeLLM("Le CA atteint CA_ACME_2025 en 2025 ({{VAR_CA_ACME_2025}}), grâce aux chantiers [P1].")
    answer = answer_question("ACME", 2025, _extraction(), _retriever(), llm)
    assert answer.mode.startswith("LLM")
    assert "1 200,0 M MAD" in answer.text and "(+20,0 %)" in answer.text
