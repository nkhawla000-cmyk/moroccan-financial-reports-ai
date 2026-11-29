"""Contrôles qualité des valeurs extraites.

Deux niveaux, à ne pas confondre :
  - ERREUR : la valeur est certainement fausse ou inutilisable
    (unité inconnue, actif différent du passif, chiffre d'affaires négatif...).
    Elle ne doit pas être utilisée tant qu'elle n'est pas corrigée.
  - ALERTE : la valeur est inhabituelle et mérite une vérification humaine,
    mais elle peut être juste (marge très élevée, forte variation, chiffre
    différent d'un rapport à l'autre à cause d'un retraitement...).

Exemple d'alerte légitime : en IFRS, la norme IAS 8 prévoit de corriger
rétrospectivement certaines erreurs dans les comparatifs. Le chiffre 2024
publié dans le rapport 2025 peut donc différer de celui publié dans le
rapport 2024. On garde alors les deux valeurs avec leur rapport d'origine.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from .indicators import DISPLAY_INDICATORS
from .schema import ExtractedValue, slugify

# Seuils documentés (modifiables).
BALANCE_TOLERANCE = 0.005      # actif et passif peuvent différer de 0,5 % (arrondis)
MARGIN_ALERT_RANGE = (-0.5, 0.5)   # marge d'exploitation hors de [-50 %, +50 %] -> alerte
YOY_ALERT_THRESHOLD = 0.5      # variation annuelle > 50 % -> alerte
YOY_INDICATORS = ("CA", "CP")  # indicateurs dont une forte variation est inhabituelle
RESTATEMENT_TOLERANCE = 0.001  # écart > 0,1 % entre deux rapports -> alerte


def _mad(value: float) -> str:
    """Montant au format français : 15 165 454 000 MAD."""
    return f"{value:,.0f}".replace(",", " ") + " MAD"


def _pct(ratio: float, signed: bool = False) -> str:
    return (f"{ratio * 100:+.1f}" if signed else f"{ratio * 100:.1f}").replace(".", ",") + " %"


class Level(str, Enum):
    ERREUR = "erreur"
    ALERTE = "alerte"


@dataclass(frozen=True)
class ControlResult:
    level: Level
    code: str
    message: str
    fact_ids: tuple[str, ...]


def _index(values: list[ExtractedValue]) -> dict[tuple[str, int, str], list[ExtractedValue]]:
    """Regroupe les valeurs par (société, exercice, indicateur)."""
    grouped: dict[tuple[str, int, str], list[ExtractedValue]] = defaultdict(list)
    for v in values:
        grouped[(v.company, v.fiscal_year, v.indicator)].append(v)
    return grouped


def _first(grouped, company, year, indicator) -> ExtractedValue | None:
    candidates = [v for v in grouped.get((company, year, indicator), []) if v.value_mad is not None]
    return candidates[0] if candidates else None


def check_units(values: list[ExtractedValue]) -> list[ControlResult]:
    results = [
        ControlResult(Level.ERREUR, "unite_inconnue",
                      f"Unité non reconnue pour {v.fact_id} (page {v.page}).", (v.fact_id,))
        for v in values if v.unit_multiplier is None
    ]
    results += [
        ControlResult(Level.ALERTE, "unite_deduite",
                      f"{v.fact_id} : aucune unité écrite dans le tableau, unité déduite "
                      f"({v.unit_raw}). À confirmer.", (v.fact_id,))
        for v in values if v.unit_multiplier is not None and v.unit_inferred
    ]
    return results


def check_unparsable(values: list[ExtractedValue]) -> list[ControlResult]:
    return [
        ControlResult(Level.ERREUR, "montant_illisible",
                      f"Montant illisible « {v.raw_value} » pour {v.fact_id} (page {v.page}).",
                      (v.fact_id,))
        for v in values if v.unit_multiplier is not None and v.value_mad is None
    ]


def check_missing(values: list[ExtractedValue], companies_years: list[tuple[str, int]]
                  ) -> list[ControlResult]:
    """Erreur si un indicateur affiché manque pour une société et un exercice attendus."""
    grouped = _index(values)
    results = []
    for company, year in companies_years:
        for indicator in DISPLAY_INDICATORS:
            if _first(grouped, company, year, indicator) is None:
                results.append(ControlResult(
                    Level.ERREUR, "valeur_manquante",
                    f"{indicator} manquant pour {company} {year}.",
                    (f"{indicator}_{slugify(company)}_{year}",)))
    return results


def check_balance(values: list[ExtractedValue]) -> list[ControlResult]:
    """Erreur certaine : total actif différent du total passif."""
    grouped = _index(values)
    results = []
    for company, year in {(c, y) for c, y, _ in grouped}:
        actif = _first(grouped, company, year, "TOTAL_ACTIF")
        passif = _first(grouped, company, year, "TOTAL_PASSIF")
        if actif is None or passif is None:
            continue
        gap = abs(actif.value_mad - passif.value_mad) / max(abs(actif.value_mad), 1.0)
        if gap > BALANCE_TOLERANCE:
            results.append(ControlResult(
                Level.ERREUR, "actif_different_passif",
                f"{company} {year} : total actif ({_mad(actif.value_mad)}) ≠ total passif "
                f"({_mad(passif.value_mad)}), écart de {_pct(gap)}. Une des deux lignes est mal lue.",
                (actif.fact_id, passif.fact_id)))
    return results


def check_signs(values: list[ExtractedValue]) -> list[ControlResult]:
    results = []
    for v in values:
        if v.value_mad is None:
            continue
        if v.indicator in ("CA", "TOTAL_ACTIF", "TOTAL_PASSIF") and v.value_mad <= 0:
            results.append(ControlResult(
                Level.ERREUR, "signe_impossible",
                f"{v.fact_id} est négatif ou nul ({_mad(v.value_mad)}) : impossible.", (v.fact_id,)))
        elif v.indicator == "CP" and v.value_mad < 0:
            results.append(ControlResult(
                Level.ALERTE, "capitaux_propres_negatifs",
                f"{v.fact_id} : capitaux propres négatifs, à vérifier.", (v.fact_id,)))
    return results


def check_margin(values: list[ExtractedValue]) -> list[ControlResult]:
    """Alerte si la marge d'exploitation (REX / CA) sort de la plage habituelle."""
    grouped = _index(values)
    results = []
    for company, year in {(c, y) for c, y, _ in grouped}:
        ca = _first(grouped, company, year, "CA")
        rex = _first(grouped, company, year, "REX")
        if ca is None or rex is None or ca.value_mad == 0:
            continue
        margin = rex.value_mad / ca.value_mad
        low, high = MARGIN_ALERT_RANGE
        if not low <= margin <= high:
            results.append(ControlResult(
                Level.ALERTE, "marge_inhabituelle",
                f"{company} {year} : marge d'exploitation de {_pct(margin)}. Vérifier la formule, "
                f"le dénominateur et les unités.", (rex.fact_id, ca.fact_id)))
    return results


def check_year_over_year(values: list[ExtractedValue]) -> list[ControlResult]:
    """Alerte si un indicateur stable (CA, capitaux propres) varie de plus de 50 %."""
    grouped = _index(values)
    results = []
    for company, year, indicator in list(grouped):
        if indicator not in YOY_INDICATORS:
            continue
        current = _first(grouped, company, year, indicator)
        previous = _first(grouped, company, year - 1, indicator)
        if current is None or previous is None or previous.value_mad == 0:
            continue
        change = current.value_mad / previous.value_mad - 1
        if abs(change) > YOY_ALERT_THRESHOLD:
            results.append(ControlResult(
                Level.ALERTE, "variation_forte",
                f"{indicator} de {company} : {_pct(change, signed=True)} entre {year - 1} et {year}. "
                f"Possible (acquisition, cession...) mais à vérifier.",
                (previous.fact_id, current.fact_id)))
    return results


def check_restatements(values: list[ExtractedValue]) -> list[ControlResult]:
    """Alerte (et non erreur) si un même chiffre diffère selon le rapport d'origine."""
    grouped = _index(values)
    results = []
    for (company, year, indicator), group in grouped.items():
        by_source = {v.source_file: v for v in group if v.value_mad is not None}
        if len(by_source) < 2:
            continue
        amounts = [v.value_mad for v in by_source.values()]
        reference = max(abs(a) for a in amounts) or 1.0
        if (max(amounts) - min(amounts)) / reference > RESTATEMENT_TOLERANCE:
            detail = " ; ".join(f"{src} : {_mad(v.value_mad)}" for src, v in by_source.items())
            results.append(ControlResult(
                Level.ALERTE, "retraitement_possible",
                f"{indicator} {company} {year} diffère selon le rapport ({detail}). "
                f"Retraitement possible (changement de méthode ou de périmètre) : les deux valeurs "
                f"sont conservées.",
                tuple({v.fact_id for v in by_source.values()})))
    return results


def run_all_controls(values: list[ExtractedValue],
                     expected: list[tuple[str, int]] | None = None) -> list[ControlResult]:
    """Lance tous les contrôles. `expected` = couples (société, exercice) attendus."""
    results = []
    results += check_units(values)
    results += check_unparsable(values)
    if expected:
        results += check_missing(values, expected)
    results += check_balance(values)
    results += check_signs(values)
    results += check_margin(values)
    results += check_year_over_year(values)
    results += check_restatements(values)
    return results


def status_by_fact(results: list[ControlResult]) -> dict[str, str]:
    """Statut de chaque fact_id : 'erreur' l'emporte sur 'alerte'. Absent = 'ok'."""
    status: dict[str, str] = {}
    for r in results:
        for fid in r.fact_ids:
            if r.level == Level.ERREUR:
                status[fid] = Level.ERREUR.value
            elif status.get(fid) != Level.ERREUR.value:
                status[fid] = Level.ALERTE.value
    return status
