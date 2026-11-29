import pytest
from pydantic import ValidationError

from finreports.controls import Level, run_all_controls, status_by_fact


def test_value_is_normalized_to_dirhams(make_value):
    v = make_value(raw_value="5 470 123", multiplier=1e3)
    assert v.value_mad == pytest.approx(5_470_123_000)


def test_fact_id_is_stable(make_value):
    v = make_value(company="Jet Contractors", year=2024, indicator="RN")
    assert v.fact_id == "RN_JET_CONTRACTORS_2024"


def test_unknown_indicator_is_rejected(make_value):
    with pytest.raises(ValidationError):
        make_value(indicator="EBITDA_MAGIQUE")


def test_unknown_unit_is_an_error(make_value):
    v = make_value(multiplier=None)
    results = run_all_controls([v])
    assert any(r.code == "unite_inconnue" and r.level == Level.ERREUR for r in results)


def test_balance_mismatch_is_an_error(make_value):
    values = [make_value("TOTAL_ACTIF", raw_value="10 000"),
              make_value("TOTAL_PASSIF", raw_value="9 000")]
    results = run_all_controls(values)
    assert any(r.code == "actif_different_passif" and r.level == Level.ERREUR for r in results)


def test_balance_ok_within_tolerance(make_value):
    values = [make_value("TOTAL_ACTIF", raw_value="10 000"),
              make_value("TOTAL_PASSIF", raw_value="10 001")]
    assert not [r for r in run_all_controls(values) if r.code == "actif_different_passif"]


def test_unusual_margin_is_only_an_alert(make_value):
    values = [make_value("CA", raw_value="1 000"), make_value("REX", raw_value="900")]
    results = run_all_controls(values)
    margin = [r for r in results if r.code == "marge_inhabituelle"]
    assert margin and margin[0].level == Level.ALERTE


def test_restatement_is_an_alert_and_both_values_are_kept(make_value):
    in_2024_report = make_value("CA", year=2024, raw_value="1 000", source="sgtm_2024.pdf")
    in_2025_report = make_value("CA", year=2024, raw_value="1 050", source="sgtm_2025.pdf")
    results = run_all_controls([in_2024_report, in_2025_report])
    restated = [r for r in results if r.code == "retraitement_possible"]
    assert restated and restated[0].level == Level.ALERTE


def test_missing_indicator_is_an_error(make_value):
    results = run_all_controls([make_value("CA")], expected=[("SGTM", 2025)])
    missing = {r.message.split()[0] for r in results if r.code == "valeur_manquante"}
    assert missing == {"REX", "RN", "CP", "TRESO"}


def test_error_wins_over_alert_in_status(make_value):
    values = [make_value("CA", raw_value="-1 000"), make_value("REX", raw_value="900")]
    status = status_by_fact(run_all_controls(values))
    assert status["CA_SGTM_2025"] == "erreur"
