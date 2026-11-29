"""Extraction par règles : retrouver chaque indicateur dans les tableaux.

Étapes pour chaque rapport :
1. la carte des états (data/document_map.json) indique la page et la zone
   de chaque état financier ;
2. layout.read_table reconstruit les lignes et colonnes du tableau ;
3. l'unité est lue dans l'en-tête du tableau (ou déduite, et alors signalée) ;
4. chaque colonne est rattachée à un exercice grâce à son en-tête ;
5. pour chaque indicateur, on prend la première ligne dont le libellé correspond
   à une des expressions de indicators.py (sans mot exclu).

Aucune IA ici : c'est la méthode de référence, à laquelle on comparera
l'extraction assistée par un LLM.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

from .indicators import INDICATORS, Indicator
from .layout import Row, Table, read_table
from .schema import ExtractedValue, Method, Scope, Stage, Statement
from .units import detect_unit

_YEAR = re.compile(r"(19|20)\d{2}")


@dataclass
class RegionTable:
    statement: str
    side: str | None
    table: Table
    unit: tuple[float, str] | None
    unit_inferred: bool
    years: list[tuple[int | None, str]]   # (exercice, en-tête) pour chaque colonne


@dataclass
class ReportExtraction:
    company: str
    source_file: str
    values: list[ExtractedValue] = field(default_factory=list)
    regions: list[RegionTable] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)


def clean_label(label: str) -> str:
    """Libellé normalisé pour la comparaison avec les expressions des indicateurs.

    '* Chiffres d'Affaires'                 -> "chiffres d'affaires"
    'III RESULTAT D'EXPLOITATION III (I - II):' -> "resultat d'exploitation"
    'T TOTAL DES CAPITAUX PROPRES (A):'     -> 'total des capitaux propres'
    """
    text = unicodedata.normalize("NFKD", label)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"\s*-\s*", " - ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Marqueurs en début de ligne : lettres verticales des tableaux, chiffres romains, puces.
    for _ in range(3):
        text = re.sub(r"^(?:[a-z]{1,2}|[ivxl]{1,5}|\*+|\d{3})\s+(?=\S)", "", text, count=1)
        text = text.lstrip("* ").strip()
    # Fin de ligne : renvois "(A):", "(2)", "(I - II):", chiffres romains, deux-points.
    for _ in range(3):
        text = re.sub(r"\s*\([^()]*\)\s*:?\s*$", "", text)
        text = re.sub(r"\s+[ivxl]{1,5}\s*$", "", text)
        text = text.rstrip(" :").strip()
    return text


def _matches(indicator: Indicator, label: str) -> str | None:
    cleaned = clean_label(label)
    if any(word in cleaned for word in indicator.exclude_words):
        return None
    for pattern in indicator.label_patterns:
        if re.search(pattern, cleaned):
            return pattern
    return None


def _column_years(headers: list[str], fiscal_year: int) -> list[tuple[int | None, str]]:
    """Exercice de chaque colonne, d'après le dernier repère de son en-tête."""
    years: list[tuple[int | None, str]] = []
    for header in headers:
        year = None
        for token in reversed(header.split()):
            found = _YEAR.search(token)
            if found:
                year = int(found.group(0))
                break
            if "precedent" in token.lower() or "précédent" in token.lower():
                year = fiscal_year - 1
                break
            if token.lower() == "exercice":
                year = fiscal_year
                break
        years.append((year, header))
    # Repli : colonnes sans repère -> ordre habituel (exercice, puis exercice précédent).
    if any(y is None for y, _ in years):
        years = [(y if y is not None else fiscal_year - i, h + " [ordre des colonnes]")
                 for i, (y, h) in enumerate(years)]
    return years


def _detect_or_infer_unit(table: Table) -> tuple[tuple[float, str] | None, bool]:
    unit = detect_unit(table.region_text)
    if unit:
        return unit, False
    raws = [c.raw for row in table.rows for c in row.cells if c is not None and c.value is not None]
    with_cents = [r for r in raws if re.search(r",\d{2}\)?$", r)]
    if raws and len(with_cents) / len(raws) >= 0.8:
        return (1.0, "dirhams (déduit : aucune unité écrite, montants avec centimes)"), True
    return None, False


def _find_row(indicator: Indicator, regions: list[RegionTable]) -> tuple[Row, RegionTable] | None:
    candidates = [r for r in regions if r.statement == indicator.statement
                  and (indicator.side is None or r.side == indicator.side)]
    for pattern in indicator.label_patterns:
        for region in candidates:
            for row in region.table.rows:
                if _matches(indicator, row.label) == pattern and any(
                        c is not None and c.value is not None for c in row.cells):
                    return row, region
    return None


def read_regions(report: dict, raw_dir: Path) -> ReportExtraction:
    """Lit les tableaux indiqués par la carte des états (sans chercher les indicateurs).
    Partagé par l'extraction par règles et l'extraction assistée par LLM."""
    result = ReportExtraction(company=report["company"], source_file=report["file"])
    fiscal_year = int(report["fiscal_year"])
    with pdfplumber.open(raw_dir / report["file"]) as pdf:
        for region in report["regions"]:
            table = read_table(pdf, region["page"], tuple(region["x_range"]),
                               tuple(region.get("y_range", (0, 10_000))))
            unit, inferred = _detect_or_infer_unit(table)
            result.regions.append(RegionTable(
                statement=region["statement"], side=region.get("side"), table=table,
                unit=unit, unit_inferred=inferred,
                years=_column_years(table.column_headers, fiscal_year)))
            if table.duplicated_layer_removed:
                result.diagnostics.append(
                    f"Page {region['page']} : couche texte répétée détectée et nettoyée "
                    f"(copies superposées du tableau).")
    return result


def values_from_row(report: dict, code: str, row: Row, region: RegionTable,
                    method: Method, note: str | None = None) -> list[ExtractedValue]:
    """Valeurs N et N-1 d'une ligne de tableau, avec leur preuve (page, ligne, colonne)."""
    fiscal_year = int(report["fiscal_year"])
    indicator = INDICATORS[code]
    values = []
    for (year, header), cell in zip(region.years, row.cells):
        if cell is None or year is None or year not in (fiscal_year, fiscal_year - 1):
            continue
        multiplier, unit_label = region.unit if region.unit else (None, None)
        values.append(ExtractedValue(
            company=report["company"], fiscal_year=year, indicator=code,
            scope=Scope(report.get("scope", "consolide")),
            statement=Statement(indicator.statement),
            raw_label=row.label, raw_value=cell.raw,
            unit_raw=unit_label, unit_multiplier=multiplier, unit_inferred=region.unit_inferred,
            source_file=report["file"], page=row.page, row_text=row.text,
            column_header=header, method=method, stage=Stage.AUTOMATIQUE, note=note,
        ))
    return values


def extract_report(report: dict, raw_dir: Path) -> ReportExtraction:
    result = read_regions(report, raw_dir)
    for code, indicator in INDICATORS.items():
        found = _find_row(indicator, result.regions)
        if found is None:
            result.diagnostics.append(f"{code} : aucune ligne trouvée.")
            continue
        row, region = found
        result.values.extend(values_from_row(report, code, row, region, Method.REGLES))
    return result


def load_document_map(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["reports"]


def extract_all(map_path: Path, raw_dir: Path) -> list[ReportExtraction]:
    return [extract_report(report, Path(raw_dir)) for report in load_document_map(map_path)]
