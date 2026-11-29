"""Évaluation de l'extraction par rapport au jeu de référence.

Le jeu de référence (data/reference/reference.csv) contient les valeurs
relevées et vérifiées à la main dans les PDF. Pour chaque valeur de
référence, on classe le résultat de l'outil en :
  - correcte  : même montant (à 0,1 % près, pour absorber les arrondis)
  - erronee   : un montant a été extrait, mais il est faux
  - manquante : l'outil n'a rien extrait

On publie séparément :
  - chaque méthode (règles, LLM), pour savoir ce que l'IA apporte vraiment ;
  - chaque étape (automatique, après revue humaine), pour ne pas mélanger
    la performance de l'outil et le travail de correction de l'analyste.
"""

from __future__ import annotations

import pandas as pd

from .schema import ExtractedValue

KEY = ["company", "fiscal_year", "indicator"]
REFERENCE_COLUMNS = KEY + ["value_mad", "source_file", "page", "verified_by", "comment"]
DEFAULT_TOLERANCE = 0.001  # 0,1 %


def to_dataframe(values: list[ExtractedValue]) -> pd.DataFrame:
    """Convertit une liste de valeurs extraites en tableau, avec leur fact_id."""
    rows = []
    for v in values:
        row = v.model_dump(mode="json")
        row["fact_id"] = v.fact_id
        rows.append(row)
    return pd.DataFrame(rows)


def load_reference(path: str, allow_unverified: bool = False) -> pd.DataFrame:
    reference = pd.read_csv(path)
    missing = set(REFERENCE_COLUMNS) - set(reference.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le jeu de référence : {sorted(missing)}")
    unverified = reference["verified_by"].isna() | (reference["verified_by"].astype(str).str.strip() == "")
    if unverified.any() and not allow_unverified:
        raise ValueError(
            f"{int(unverified.sum())} valeur(s) de référence non vérifiée(s) : "
            "remplir la colonne verified_by après vérification dans le PDF.")
    return reference


def compare(extracted: pd.DataFrame, reference: pd.DataFrame,
            tolerance: float = DEFAULT_TOLERANCE) -> pd.DataFrame:
    """Compare chaque valeur de référence avec la valeur extraite correspondante."""
    rows = []
    for _, ref in reference.iterrows():
        mask = ((extracted["company"] == ref["company"])
                & (extracted["fiscal_year"] == ref["fiscal_year"])
                & (extracted["indicator"] == ref["indicator"])) if len(extracted) else []
        candidates = extracted[mask] if len(extracted) else extracted
        candidates = candidates[candidates["value_mad"].notna()] if len(candidates) else candidates

        # Si la référence précise un rapport source, on compare avec la valeur de ce rapport
        # (un chiffre 2024 peut différer entre le rapport 2024 et le rapport 2025).
        if len(candidates) and pd.notna(ref.get("source_file")):
            same_source = candidates[candidates["source_file"] == ref["source_file"]]
            if len(same_source):
                candidates = same_source

        expected = float(ref["value_mad"])
        if not len(candidates):
            outcome, got, rel_error = "manquante", None, None
        else:
            got = float(candidates.iloc[0]["value_mad"])
            rel_error = abs(got - expected) / max(abs(expected), 1.0)
            outcome = "correcte" if rel_error <= tolerance else "erronee"
        rows.append({
            "company": ref["company"], "fiscal_year": int(ref["fiscal_year"]),
            "indicator": ref["indicator"], "reference_value": expected,
            "extracted_value": got, "relative_error": rel_error, "outcome": outcome,
        })
    return pd.DataFrame(rows)


def summarize(comparison: pd.DataFrame) -> dict[str, int | float]:
    counts = comparison["outcome"].value_counts()
    total = int(len(comparison))
    correct = int(counts.get("correcte", 0))
    return {
        "correctes": correct,
        "erronees": int(counts.get("erronee", 0)),
        "manquantes": int(counts.get("manquante", 0)),
        "total": total,
        "taux_correct": round(correct / total, 3) if total else 0.0,
    }


def evaluate_by_method_and_stage(extracted: pd.DataFrame, reference: pd.DataFrame,
                                 tolerance: float = DEFAULT_TOLERANCE) -> pd.DataFrame:
    """Tableau publié dans le README : une ligne par (méthode, étape)."""
    rows = []
    for (method, stage), group in extracted.groupby(["method", "stage"]):
        summary = summarize(compare(group, reference, tolerance))
        rows.append({"methode": method, "etape": stage, **summary})
    return pd.DataFrame(rows).sort_values(["etape", "methode"]).reset_index(drop=True)
