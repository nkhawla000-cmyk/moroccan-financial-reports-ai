"""Logique de l'interface (sans Gradio), pour pouvoir la tester simplement."""

from __future__ import annotations

import re

import pandas as pd

from .demo import DATA, PROCESSED, ask, resources
from .proof import page_image

INDICATOR_NAMES = {"CA": "Chiffre d'affaires", "REX": "Résultat d'exploitation",
                   "RN": "Résultat net (ensemble consolidé)", "CP": "Capitaux propres",
                   "TRESO": "Trésorerie actif", "TOTAL_ACTIF": "Total actif", "TOTAL_PASSIF": "Total passif"}


def _fact_proof(answer, extraction: pd.DataFrame):
    """Page de l'état financier du premier chiffre extrait cité, avec N et N-1 surlignés."""
    for fact in answer.facts:
        if fact.source.startswith("calcul"):
            continue
        code = fact.fact_id.split("_")[0] if not fact.fact_id.startswith("TOTAL_") else "_".join(fact.fact_id.split("_")[:2])
        rows = extraction[(extraction["company"] == answer.company) & (extraction["indicator"] == code)]
        if rows.empty:
            continue
        page = int(rows.iloc[0]["page"])
        highlights = rows[rows["page"] == page]["raw_value"].astype(str).tolist()
        pdf = DATA / "raw" / rows.iloc[0]["source_file"]
        caption = f"{INDICATOR_NAMES.get(code, code)} — {rows.iloc[0]['source_file']}, page {page}"
        return page_image(pdf, page, highlights=highlights), caption
    return None, ""


def _passage_proof(answer):
    cited = [int(i) for i in re.findall(r"\[P(\d+)\]", answer.text)]
    index = (cited[0] if cited else 1) - 1
    if not 0 <= index < len(answer.passages):
        return None, ""
    p = answer.passages[index].passage
    return page_image(DATA / "raw" / p.source_file, p.page, half=p.half), f"[P{index + 1}] {p.citation}"


def analyse(company: str, question: str):
    res = resources()
    answer = ask(company, question.strip() or None)
    lines = [f"### {company} — rapport annuel {answer.fiscal_year}", "", answer.text, "",
             f"<sub>Rédaction : {answer.mode} · Recherche des passages : {res.retriever_name}</sub>"]
    if answer.warnings:
        lines += ["", "**Points de vigilance (contrôles automatiques)**"]
        lines += [f"- {w}" for w in answer.warnings]
    facts = pd.DataFrame([{"Fait": f.label, "Valeur": f.display, "Source": f.source, "Contrôle": f.status}
                          for f in answer.facts])
    passages = []
    for i, hit in enumerate(answer.passages, start=1):
        excerpt = re.sub(r"\s+", " ", hit.passage.text)[:600]
        passages.append(f"**[P{i}] {hit.passage.citation}**\n\n> {excerpt}…")
    fact_img, fact_caption = _fact_proof(answer, res.extraction)
    passage_img, passage_caption = _passage_proof(answer)
    proofs = (f"**Preuve 1 — chiffre :** {fact_caption}  \n**Preuve 2 — explication :** {passage_caption}")
    return "\n".join(lines), facts, fact_img, passage_img, proofs, "\n\n".join(passages)


def extraction_view(company: str):
    res = resources()
    rows = res.extraction[res.extraction["company"] == company].copy()
    table = pd.DataFrame({
        "Indicateur": rows["indicator"].map(INDICATOR_NAMES).fillna(rows["indicator"]),
        "Exercice": rows["fiscal_year"],
        "Libellé dans le rapport": rows["raw_label"],
        "Montant écrit": rows["raw_value"],
        "Unité": rows["unit_raw"],
        "Montant (MAD)": rows["value_mad"].map(lambda v: f"{v:,.0f}".replace(",", " ")),
        "Page": rows["page"],
        "Contrôle": rows["control_status"],
    })
    controls = res.controls
    if len(controls):
        ids = set(rows["fact_id"])
        mine = controls[controls["fact_ids"].fillna("").map(lambda s: bool(ids & set(s.split())))]
        notes = "\n".join(f"- **{c['niveau']}** · {c['message']}" for _, c in mine.iterrows())
    else:
        notes = ""
    return table, notes or "Aucune alerte pour cette société."


def evaluation_view():
    path = PROCESSED / "evaluation.csv"
    if not path.exists():
        return pd.DataFrame(), "Lancer `python -m finreports.cli evaluate` pour produire l'évaluation."
    return pd.read_csv(path), (
        "Comparaison avec un jeu de référence de 42 valeurs relevées et vérifiées à la main dans les PDF. "
        "Les règles ont été mises au point sur ces mêmes rapports : ce score montre que la chaîne "
        "fonctionne de bout en bout, il ne mesure pas la généralisation à d'autres sociétés.")
