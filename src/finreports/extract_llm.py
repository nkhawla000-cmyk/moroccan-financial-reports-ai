"""Extraction assistée par un LLM : le modèle reconnaît les libellés, le code lit les montants.

Pourquoi ce partage des rôles ?
- Reconnaître qu'une ligne « RÉSULTAT OPERATIONNEL » joue le rôle du résultat
  d'exploitation, ou qu'il faut prendre « Résultat net de l'ensemble consolidé »
  et pas « part du Groupe », c'est une tâche de compréhension du langage :
  un LLM peut éviter d'écrire une règle pour chaque variante de libellé.
- Recopier un montant, en revanche, doit être exact : on ne laisse pas le
  modèle réécrire les chiffres. Il renvoie seulement un NUMÉRO DE LIGNE, et le
  montant est lu par le même parseur que la méthode par règles.

Les valeurs produites ont method = "llm" : l'évaluation compare directement
les deux méthodes sur le même jeu de référence.
"""

from __future__ import annotations

from pathlib import Path

from .extract_rules import ReportExtraction, RegionTable, load_document_map, read_regions, values_from_row
from .indicators import INDICATORS
from .llm import LLM, parse_json_object
from .schema import Method

SYSTEM_PROMPT = (
    "Tu es analyste financier. On te donne les libellés des lignes d'un état financier "
    "consolidé d'une entreprise marocaine (normes marocaines, méthodologie CNC). "
    "Pour chaque indicateur demandé, indique le numéro de la ligne qui le contient, "
    "ou null si aucune ligne ne correspond. Ne devine pas : en cas de doute, null. "
    "Réponds uniquement avec un objet JSON."
)

STATEMENT_NAMES = {"bilan": "bilan consolidé", "compte_de_resultat": "compte de produits et charges consolidé"}


def _indicators_for(statement: str, side: str | None) -> list[str]:
    return [code for code, ind in INDICATORS.items()
            if ind.statement == statement and (ind.side is None or ind.side == side)]


def _statements(regions: list[RegionTable]) -> list[list[RegionTable]]:
    """Regroupe les morceaux d'un même état financier. Un état peut s'étendre sur
    plusieurs pages (le compte de résultat de Jet Contractors : pages 61 et 62) :
    le modèle doit voir l'état ENTIER, sinon il choisit la ligne la plus proche
    sur la mauvaise page au lieu de répondre null."""
    groups: dict[tuple[str, str | None], list[RegionTable]] = {}
    for region in regions:
        groups.setdefault((region.statement, region.side), []).append(region)
    return list(groups.values())


def build_prompt(company: str, regions: list[RegionTable], codes: list[str]) -> tuple[str, list[tuple]]:
    """Prompt pour un état financier (une ou plusieurs pages). Renvoie aussi, pour
    chaque numéro proposé au modèle, le morceau de tableau et la ligne correspondants."""
    candidates = [(region, row) for region in regions for row in region.table.rows
                  if row.label.strip() and any(c is not None and c.value is not None for c in row.cells)]
    lines = "\n".join(f"{n}: {row.label.strip()}" for n, (_, row) in enumerate(candidates))
    wanted = "\n".join(f"- {code} : {INDICATORS[code].name}. {INDICATORS[code].definition}" for code in codes)
    first = regions[0]
    side = f", partie {first.side}" if first.side else ""
    pages = sorted({r.table.page for r in regions})
    where = f"pages {', '.join(map(str, pages))}" if len(pages) > 1 else f"page {pages[0]}"
    prompt = (
        f"Société : {company}\nTableau : {STATEMENT_NAMES[first.statement]}{side} ({where})\n\n"
        f"Indicateurs recherchés :\n{wanted}\n\n"
        f"Lignes du tableau, dans l'ordre (numéro: libellé) :\n{lines}\n\n"
        "Réponds avec un objet JSON de la forme "
        + "{" + ", ".join(f'"{c}": numéro ou null' for c in codes) + "}."
    )
    return prompt, candidates


def extract_report_llm(report: dict, raw_dir: Path, llm: LLM) -> ReportExtraction:
    result = read_regions(report, raw_dir)
    found: set[str] = set()
    for regions in _statements(result.regions):
        codes = _indicators_for(regions[0].statement, regions[0].side)
        if not codes:
            continue
        prompt, candidates = build_prompt(report["company"], regions, codes)
        pages = "/".join(str(r.table.page) for r in regions)
        try:
            answer = parse_json_object(llm.complete(SYSTEM_PROMPT, prompt, json_mode=True))
        except Exception as exc:  # réponse illisible : on le note, on ne l'invente pas
            result.diagnostics.append(f"Page {pages} : réponse du LLM illisible ({exc}).")
            continue
        for code in codes:
            number = answer.get(code)
            if number is None:
                continue
            if not isinstance(number, int) or not 0 <= number < len(candidates):
                result.diagnostics.append(f"{code} : numéro de ligne invalide renvoyé par le LLM ({number!r}).")
                continue
            region, row = candidates[number]
            values = values_from_row(report, code, row, region, Method.LLM, note=f"modèle : {llm.name}")
            if values:
                result.values.extend(values)
                found.add(code)
    for code in INDICATORS:
        if code not in found:
            result.diagnostics.append(f"{code} : non trouvé par le LLM.")
    return result


def extract_all_llm(map_path: Path, raw_dir: Path, llm: LLM) -> list[ReportExtraction]:
    return [extract_report_llm(report, Path(raw_dir), llm) for report in load_document_map(map_path)]
