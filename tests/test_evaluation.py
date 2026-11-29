import pandas as pd

from finreports.evaluation import compare, evaluate_by_method_and_stage, summarize, to_dataframe
from finreports.schema import Method, Stage


def _reference():
    return pd.DataFrame([
        {"company": "SGTM", "fiscal_year": 2025, "indicator": "CA", "value_mad": 1_000_000.0,
         "source_file": "sgtm_2025.pdf", "page": 10, "verified_by": "KN", "comment": ""},
        {"company": "SGTM", "fiscal_year": 2025, "indicator": "RN", "value_mad": 50_000.0,
         "source_file": "sgtm_2025.pdf", "page": 10, "verified_by": "KN", "comment": ""},
        {"company": "SGTM", "fiscal_year": 2025, "indicator": "CP", "value_mad": 300_000.0,
         "source_file": "sgtm_2025.pdf", "page": 12, "verified_by": "KN", "comment": ""},
    ])


def test_correct_wrong_and_missing_are_counted(make_value):
    extracted = to_dataframe([
        make_value("CA", raw_value="1 000"),      # 1 000 000 MAD : correcte
        make_value("RN", raw_value="5 000"),      # 5 000 000 MAD : erronée (unité ou colonne)
    ])                                            # CP absent : manquante
    summary = summarize(compare(extracted, _reference()))
    assert summary == {"correctes": 1, "erronees": 1, "manquantes": 1, "total": 3,
                       "taux_correct": 0.333}


def test_results_are_published_by_method_and_stage(make_value):
    extracted = to_dataframe([
        make_value("CA", raw_value="1 000", method=Method.REGLES, stage=Stage.AUTOMATIQUE),
        make_value("CA", raw_value="1 000", method=Method.LLM, stage=Stage.AUTOMATIQUE),
        make_value("RN", raw_value="50", method=Method.LLM, stage=Stage.AUTOMATIQUE),
        make_value("CA", raw_value="1 000", method=Method.LLM, stage=Stage.APRES_REVUE),
        make_value("RN", raw_value="50", method=Method.LLM, stage=Stage.APRES_REVUE),
        make_value("CP", raw_value="300", method=Method.MANUEL, stage=Stage.APRES_REVUE),
    ])
    table = evaluate_by_method_and_stage(extracted, _reference())
    llm_auto = table[(table["methode"] == "llm") & (table["etape"] == "automatique")].iloc[0]
    assert (llm_auto["correctes"], llm_auto["manquantes"]) == (2, 1)
    rules_auto = table[(table["methode"] == "regles") & (table["etape"] == "automatique")].iloc[0]
    assert rules_auto["correctes"] == 1
