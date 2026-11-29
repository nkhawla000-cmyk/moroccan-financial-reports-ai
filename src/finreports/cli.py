"""Commandes du projet.

    python -m finreports.cli extract       # extraction par règles + contrôles
    python -m finreports.cli extract-llm   # extraction assistée par LLM (LLM_PROVIDER=ollama|watsonx)
    python -m finreports.cli evaluate      # comparaison avec le jeu de référence vérifié
    python -m finreports.cli index         # découpage des rapports en passages (RAG)
    python -m finreports.cli ask "TGCC"    # question de démonstration sur une société

Résultats écrits dans data/processed/ :
    extraction_regles.csv    une ligne par valeur, avec sa preuve (page, ligne, colonne)
    extraction_llm.csv       idem, libellés reconnus par le LLM
    passages.jsonl           passages des rapports, avec société, exercice et page
    controles.csv            erreurs et alertes
    finreports.db            base SQLite (toutes les exécutions)
    evaluation.csv           résultats de l'évaluation par méthode et par étape
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .controls import run_all_controls, status_by_fact
from .evaluation import compare, evaluate_by_method_and_stage, load_reference, to_dataframe
from .extract_rules import extract_all
from .storage import new_run_id, save_values

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"


def _save_extraction(reports, csv_name: str, run_label: str, controls_name: str) -> None:
    values = [v for r in reports for v in r.values]
    expected = [(r.company, year) for r in reports for year in
                {v.fiscal_year for v in r.values}]
    controls = run_all_controls(values, expected=expected)
    statuses = status_by_fact(controls)

    frame = to_dataframe(values)
    frame["control_status"] = frame["fact_id"].map(statuses).fillna("ok")
    frame.to_csv(PROCESSED / csv_name, index=False)
    pd.DataFrame([{"niveau": c.level.value, "code": c.code, "message": c.message,
                   "fact_ids": " ".join(c.fact_ids)} for c in controls],
                 columns=["niveau", "code", "message", "fact_ids"]
                 ).to_csv(PROCESSED / controls_name, index=False)
    save_values(values, str(PROCESSED / "finreports.db"), new_run_id(run_label), statuses)

    for r in reports:
        print(f"{r.company} : {len(r.values)} valeurs extraites")
        for d in r.diagnostics:
            print(f"   - {d}")
    errors = sum(c.level.value == "erreur" for c in controls)
    alerts = sum(c.level.value == "alerte" for c in controls)
    print(f"Contrôles : {errors} erreur(s), {alerts} alerte(s).")


def cmd_extract(_: argparse.Namespace) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    reports = extract_all(DATA / "document_map.json", DATA / "raw")
    _save_extraction(reports, "extraction_regles.csv", "regles", "controles.csv")
    print("Détail des contrôles : data/processed/controles.csv")


def cmd_extract_llm(_: argparse.Namespace) -> None:
    from .extract_llm import extract_all_llm
    from .llm import get_llm

    llm = get_llm()
    if llm is None:
        raise SystemExit("Aucun LLM configuré : définir LLM_PROVIDER=ollama ou LLM_PROVIDER=watsonx.")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print(f"Modèle : {llm.name}")
    reports = extract_all_llm(DATA / "document_map.json", DATA / "raw", llm)
    _save_extraction(reports, "extraction_llm.csv", "llm", "controles_llm.csv")
    print("Détail des contrôles : data/processed/controles_llm.csv")


def cmd_index(_: argparse.Namespace) -> None:
    from .documents import report_passages, save_passages
    from .extract_rules import load_document_map

    passages = []
    for report in load_document_map(DATA / "document_map.json"):
        found = report_passages(DATA / "raw" / report["file"], report["company"], int(report["fiscal_year"]))
        print(f"{report['company']} : {len(found)} passages")
        passages.extend(found)
    save_passages(passages, PROCESSED / "passages.jsonl")


def cmd_ask(args: argparse.Namespace) -> None:
    from .demo import ask

    answer = ask(args.company, args.question)
    print(f"[{answer.mode}]\n\n{answer.text}\n")
    for w in answer.warnings:
        print(f"! {w}")
    print("\nFaits utilisés :")
    for f in answer.facts:
        print(f"  {f.label:<45} {f.display:>18}   {f.source}   [{f.status}]")
    print("\nPassages :")
    for i, h in enumerate(answer.passages, start=1):
        print(f"  [P{i}] {h.passage.citation}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    reference = load_reference(str(DATA / "reference" / "reference.csv"),
                               allow_unverified=args.allow_unverified)
    extracted = pd.read_csv(PROCESSED / "extraction_regles.csv")
    for extra in ("extraction_llm.csv", "extraction_revue.csv"):
        if (PROCESSED / extra).exists():
            extracted = pd.concat([extracted, pd.read_csv(PROCESSED / extra)], ignore_index=True)
    table = evaluate_by_method_and_stage(extracted, reference)
    table.to_csv(PROCESSED / "evaluation.csv", index=False)
    print(table.to_string(index=False))

    # Détail valeur par valeur : quelle ligne chaque méthode a choisie quand elle se trompe.
    details = []
    for (method, stage), group in extracted.groupby(["method", "stage"]):
        comparison = compare(group, reference).assign(methode=method, etape=stage)
        chosen = group[["company", "fiscal_year", "indicator", "raw_label", "page"]]
        details.append(comparison.merge(chosen, on=["company", "fiscal_year", "indicator"], how="left"))
    details = pd.concat(details, ignore_index=True)
    details.to_csv(PROCESSED / "evaluation_detail.csv", index=False)
    wrong = details[details["outcome"] != "correcte"]
    if len(wrong):
        print("\nValeurs erronées ou manquantes (détail dans data/processed/evaluation_detail.csv) :")
        for _, w in wrong.iterrows():
            got = "rien" if pd.isna(w["extracted_value"]) else f"{w['extracted_value']:,.0f}".replace(",", " ")
            expected = f"{w['reference_value']:,.0f}".replace(",", " ")
            print(f"  [{w['methode']}] {w['company']} {w['indicator']} {w['fiscal_year']} : "
                  f"ligne choisie « {w['raw_label']} » (page {w['page']}), {got} au lieu de {expected}")
    if args.allow_unverified:
        print("\nATTENTION : référence pas encore entièrement vérifiée, résultats provisoires.")


def _row_to_value(row):
    """Ligne de CSV -> ExtractedValue (pour relancer les contrôles)."""
    from .schema import ExtractedValue

    fields = ["company", "fiscal_year", "indicator", "scope", "statement", "raw_label", "raw_value",
              "unit_raw", "unit_multiplier", "unit_inferred", "source_file", "page", "row_text",
              "column_header", "method", "stage", "note"]
    data = {k: (None if pd.isna(row[k]) else row[k]) for k in fields}
    data["raw_value"], data["raw_label"] = str(data["raw_value"]), str(data["raw_label"])
    data["row_text"], data["column_header"] = str(data["row_text"]), str(data["column_header"] or "")
    data["fiscal_year"], data["page"] = int(data["fiscal_year"]), int(data["page"])
    data["unit_inferred"] = bool(data["unit_inferred"])
    return ExtractedValue(**data)


REVIEW_FILE = DATA / "review" / "corrections.csv"
REVIEW_COLUMNS = ["company", "fiscal_year", "indicator", "method", "raw_value", "page",
                  "reviewed_by", "comment"]


def cmd_review(_: argparse.Namespace) -> None:
    """Revue humaine : seules les valeurs en ERREUR de contrôle sont à revoir.

    1. La commande liste ces valeurs (méthode par méthode).
    2. La personne qui relit corrige celles qui sont fausses dans
       data/review/corrections.csv, en recopiant le montant lu dans le PDF.
    3. La commande produit les valeurs « après revue » (extraction_revue.csv),
       que l'évaluation compare à la référence comme les autres.
    """
    from .numbers import parse_amount

    REVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not REVIEW_FILE.exists():
        pd.DataFrame(columns=REVIEW_COLUMNS).to_csv(REVIEW_FILE, index=False)
    corrections = pd.read_csv(REVIEW_FILE, dtype=str, keep_default_na=False)
    corrections = corrections[corrections["reviewed_by"].str.strip() != ""]

    reviewed = []
    for name in ("extraction_regles.csv", "extraction_llm.csv"):
        if not (PROCESSED / name).exists():
            continue
        frame = pd.read_csv(PROCESSED / name)
        to_check = frame[frame["control_status"] == "erreur"]
        method = frame["method"].iloc[0]
        print(f"[{method}] {len(to_check)} valeur(s) en erreur de contrôle à revoir"
              + (" :" if len(to_check) else "."))
        for _, v in to_check.iterrows():
            print(f"   {v['company']} {v['indicator']} {v['fiscal_year']} : « {v['raw_label']} » "
                  f"= {v['raw_value']} (page {v['page']})")
        after = frame.copy()
        after["stage"] = "apres_revue"
        for column in ("raw_value", "raw_label", "note"):
            after[column] = after[column].astype(object)
        for _, c in corrections[corrections["method"] == method].iterrows():
            mask = ((after["company"] == c["company"]) & (after["fiscal_year"] == int(c["fiscal_year"]))
                    & (after["indicator"] == c["indicator"]))
            for i in after.index[mask]:
                after.loc[i, "raw_value"] = c["raw_value"]
                after.loc[i, "value_mad"] = parse_amount(c["raw_value"]) * after.loc[i, "unit_multiplier"]
                after.loc[i, "page"] = int(c["page"])
                after.loc[i, "raw_label"] = f"(revue) {c['comment']}"
                after.loc[i, "note"] = f"corrigé par {c['reviewed_by']}"
        # Les contrôles sont relancés sur les valeurs corrigées.
        values = [_row_to_value(r) for _, r in after.iterrows()]
        statuses = status_by_fact(run_all_controls(values))
        after["control_status"] = after["fact_id"].map(statuses).fillna("ok")
        remaining = int((after["control_status"] == "erreur").sum())
        print(f"   après revue : {remaining} valeur(s) encore en erreur de contrôle.")
        reviewed.append(after)
    pd.concat(reviewed, ignore_index=True).to_csv(PROCESSED / "extraction_revue.csv", index=False)
    print(f"{len(corrections)} correction(s) appliquée(s). Lancer ensuite : python -m finreports.cli evaluate")


def cmd_sign_reference(args: argparse.Namespace) -> None:
    """Signe le jeu de référence APRÈS vérification de chaque valeur dans la fiche
    docs/verification/fiche_verification_reference.pdf. Une valeur fausse se corrige
    d'abord dans data/reference/reference.csv."""
    path = DATA / "reference" / "reference.csv"
    reference = pd.read_csv(path, dtype=str, keep_default_na=False)
    empty = reference["verified_by"].str.strip() == ""
    reference.loc[empty, "verified_by"] = args.by
    reference.to_csv(path, index=False)
    print(f"{int(empty.sum())} valeur(s) signée(s) par {args.by}.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="finreports")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("extract", help="Extraction par règles et contrôles").set_defaults(func=cmd_extract)
    ev = sub.add_parser("evaluate", help="Évaluation contre le jeu de référence")
    ev.add_argument("--allow-unverified", action="store_true",
                    help="Accepte une référence pas encore vérifiée (résultats provisoires)")
    ev.set_defaults(func=cmd_evaluate)
    sub.add_parser("extract-llm", help="Extraction assistée par LLM").set_defaults(func=cmd_extract_llm)
    sub.add_parser("index", help="Découpage des rapports en passages").set_defaults(func=cmd_index)
    sub.add_parser("review", help="Revue humaine des valeurs en erreur de contrôle").set_defaults(func=cmd_review)
    sign = sub.add_parser("sign-reference", help="Signe la référence après vérification manuelle")
    sign.add_argument("--by", required=True, help="Nom de la personne qui a vérifié")
    sign.set_defaults(func=cmd_sign_reference)
    ask = sub.add_parser("ask", help="Question de démonstration sur une société")
    ask.add_argument("company", help="SGTM, TGCC ou \"Jet Contractors\"")
    ask.add_argument("question", nargs="?", default=None)
    ask.set_defaults(func=cmd_ask)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
