"""Question sur une société : chiffres vérifiés + explications sourcées (RAG).

Le principe qui rend la réponse fiable : LE LLM N'ÉCRIT AUCUN CHIFFRE.

1. Les FAITS viennent de l'extraction des états financiers (avec leur page)
   ou d'un calcul fait en Python (variations, marges). Chaque fait a un
   identifiant, ex. CA_TGCC_2025.
2. Les PASSAGES viennent du rapport annuel, recherchés uniquement dans le
   rapport de la société demandée (filtre par métadonnées).
3. Le LLM rédige la réponse en écrivant les identifiants entre accolades,
   ex. « le chiffre d'affaires atteint {CA_TGCC_2025} », et cite ses
   passages, ex. [P2].
4. Le code vérifie la réponse : identifiants connus, passages existants, et
   aucun chiffre écrit à la main (seules les années sont tolérées). Si la
   vérification échoue, on redemande une fois, puis on utilise un modèle
   de texte fixe. Enfin, le code remplace chaque identifiant par sa valeur.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .llm import LLM
from .retrieval import Hit
from .schema import slugify

DEFAULT_QUESTION = ("Comment ont évolué le chiffre d'affaires et la rentabilité du groupe "
                    "sur l'exercice, et qu'est-ce qui explique cette évolution ?")

# La recherche TF-IDF compare des mots : on ajoute à la question le vocabulaire
# que les rapports utilisent pour commenter leurs résultats.
RETRIEVAL_HINT = ("chiffre d'affaires consolidé progression hausse baisse résultat d'exploitation "
                  "rentabilité amélioration grâce à")

SYSTEM_PROMPT = """Tu es analyste crédit. Tu réponds en français, en 4 à 7 phrases, à partir de deux sources seulement :
1) une liste de FAITS chiffrés vérifiés, chacun avec un identifiant ;
2) des PASSAGES du rapport annuel de la société, numérotés [P1], [P2], etc.

Règles strictes :
- N'écris AUCUN chiffre toi-même. Pour donner un montant ou un pourcentage, écris l'identifiant du fait entre accolades, par exemple {CA_SGTM_2025}. Les années (comme 2024 ou 2025) sont autorisées.
- Les explications (causes, contexte) viennent uniquement des passages. Après chaque explication, cite le passage entre crochets, par exemple [P2].
- Si les passages n'expliquent pas une évolution, dis-le simplement.
- Pas de conseil d'investissement, pas de titre, pas de liste à puces."""

_PLACEHOLDER = re.compile(r"\{([A-Z0-9_]+)\}")
_CITATION = re.compile(r"\[P(\d+)\]")
_YEAR = re.compile(r"\b(19|20)\d{2}\b")


@dataclass
class Fact:
    fact_id: str
    label: str
    value: float
    display: str
    source: str
    status: str = "ok"


@dataclass
class Answer:
    company: str
    fiscal_year: int
    question: str
    text: str
    mode: str
    facts: list[Fact]
    passages: list[Hit]
    warnings: list[str] = field(default_factory=list)


def fmt_mad(value: float) -> str:
    millions = f"{value / 1e6:,.1f}".replace(",", " ").replace(".", ",")
    return f"{millions} M MAD"


def fmt_pct(ratio: float, signed: bool = False) -> str:
    text = f"{ratio * 100:+.1f}" if signed else f"{ratio * 100:.1f}"
    return text.replace(".", ",") + " %"


def build_facts(extraction: pd.DataFrame, company: str, fiscal_year: int) -> dict[str, Fact]:
    """Faits extraits (N et N-1) et faits calculés en Python pour une société."""
    rows = extraction[(extraction["company"] == company) & extraction["value_mad"].notna()]
    slug = slugify(company)
    facts: dict[str, Fact] = {}
    names = {"CA": "Chiffre d'affaires", "REX": "Résultat d'exploitation",
             "RN": "Résultat net de l'ensemble consolidé", "CP": "Capitaux propres",
             "TRESO": "Trésorerie actif", "TOTAL_ACTIF": "Total actif", "TOTAL_PASSIF": "Total passif"}
    for _, r in rows.iterrows():
        if int(r["fiscal_year"]) not in (fiscal_year, fiscal_year - 1):
            continue
        fid = f"{r['indicator']}_{slug}_{int(r['fiscal_year'])}"
        facts[fid] = Fact(fid, f"{names.get(r['indicator'], r['indicator'])} {int(r['fiscal_year'])}",
                          float(r["value_mad"]), fmt_mad(float(r["value_mad"])),
                          f"{r['source_file']}, p. {int(r['page'])}",
                          str(r.get("control_status", "ok") or "ok"))

    def get(code, year):
        fact = facts.get(f"{code}_{slug}_{year}")
        return fact.value if fact else None

    n, p = fiscal_year, fiscal_year - 1

    def add(fid, label, value, display, formula, inputs):
        statuses = [facts[i].status for i in inputs if i in facts]
        status = "erreur" if "erreur" in statuses else "alerte" if "alerte" in statuses else "ok"
        facts[fid] = Fact(fid, label, value, display, f"calcul : {formula}", status)

    for code, name in (("CA", "chiffre d'affaires"), ("REX", "résultat d'exploitation"), ("RN", "résultat net")):
        a, b = get(code, n), get(code, p)
        if a is not None and b not in (None, 0):
            add(f"VAR_{code}_{slug}_{n}", f"Variation du {name} {p}→{n}", a / b - 1,
                fmt_pct(a / b - 1, signed=True), f"{code} {n} / {code} {p} − 1",
                [f"{code}_{slug}_{n}", f"{code}_{slug}_{p}"])
    for year in (n, p):
        ca, rex, rn = get("CA", year), get("REX", year), get("RN", year)
        cp, total = get("CP", year), get("TOTAL_PASSIF", year)
        if ca and rex is not None:
            add(f"MARGE_EXPL_{slug}_{year}", f"Marge d'exploitation {year}", rex / ca,
                fmt_pct(rex / ca), f"REX {year} / CA {year}", [f"REX_{slug}_{year}", f"CA_{slug}_{year}"])
        if ca and rn is not None:
            add(f"MARGE_NETTE_{slug}_{year}", f"Marge nette {year}", rn / ca,
                fmt_pct(rn / ca), f"RN {year} / CA {year}", [f"RN_{slug}_{year}", f"CA_{slug}_{year}"])
        if total and cp is not None:
            add(f"RATIO_CP_{slug}_{year}", f"Capitaux propres / total bilan {year}", cp / total,
                fmt_pct(cp / total), f"CP {year} / total passif {year}",
                [f"CP_{slug}_{year}", f"TOTAL_PASSIF_{slug}_{year}"])
    return facts


def check_draft(draft: str, facts: dict[str, Fact], n_passages: int) -> list[str]:
    """Problèmes d'une réponse du LLM (liste vide = réponse acceptée)."""
    problems = []
    unknown = sorted({f for f in _PLACEHOLDER.findall(draft) if f not in facts})
    if unknown:
        problems.append(f"identifiants inconnus : {', '.join(unknown)}")
    bad = sorted({int(i) for i in _CITATION.findall(draft) if not 1 <= int(i) <= n_passages})
    if bad:
        problems.append(f"passages inexistants : {', '.join(f'P{i}' for i in bad)}")
    rest = _YEAR.sub("", _CITATION.sub("", _PLACEHOLDER.sub("", draft)))
    digits = re.findall(r"\S*\d\S*", rest)
    if digits:
        problems.append(f"chiffres écrits à la main : {' '.join(digits[:5])}")
    if not _PLACEHOLDER.search(draft):
        problems.append("aucun fait chiffré cité")
    return problems


def fill(draft: str, facts: dict[str, Fact]) -> str:
    return _PLACEHOLDER.sub(lambda m: facts[m.group(1)].display if m.group(1) in facts else m.group(0), draft)


def template_draft(company: str, fiscal_year: int, facts: dict[str, Fact]) -> str:
    """Réponse sans LLM : un texte fixe, rempli avec les mêmes identifiants."""
    s, n, p = slugify(company), fiscal_year, fiscal_year - 1
    has = lambda *ids: all(i in facts for i in ids)
    parts = []
    if has(f"CA_{s}_{n}", f"CA_{s}_{p}", f"VAR_CA_{s}_{n}"):
        parts.append(f"En {n}, le chiffre d'affaires consolidé de {company} atteint {{CA_{s}_{n}}}, "
                     f"contre {{CA_{s}_{p}}} en {p} ({{VAR_CA_{s}_{n}}}).")
    if has(f"REX_{s}_{n}", f"REX_{s}_{p}", f"MARGE_EXPL_{s}_{n}", f"MARGE_EXPL_{s}_{p}"):
        parts.append(f"Le résultat d'exploitation passe de {{REX_{s}_{p}}} à {{REX_{s}_{n}}} ; "
                     f"la marge d'exploitation est de {{MARGE_EXPL_{s}_{n}}}, contre {{MARGE_EXPL_{s}_{p}}} en {p}.")
    if has(f"RN_{s}_{n}", f"VAR_RN_{s}_{n}"):
        parts.append(f"Le résultat net de l'ensemble consolidé s'établit à {{RN_{s}_{n}}} ({{VAR_RN_{s}_{n}}}).")
    if has(f"RATIO_CP_{s}_{n}"):
        parts.append(f"Les capitaux propres représentent {{RATIO_CP_{s}_{n}}} du total du bilan.")
    parts.append("Les explications données par l'entreprise sont dans les passages du rapport cités ci-dessous.")
    return " ".join(parts)


def _user_prompt(question: str, company: str, fiscal_year: int,
                 facts: dict[str, Fact], hits: list[Hit]) -> str:
    fact_lines = "\n".join(f"{{{f.fact_id}}} = {f.label} : {f.display}" for f in facts.values())
    passage_lines = "\n\n".join(f"[P{i}] (page {h.passage.page})\n{h.passage.text}"
                                for i, h in enumerate(hits, start=1))
    return (f"Question : {question}\nSociété : {company} — rapport de l'exercice {fiscal_year}\n\n"
            f"FAITS (à citer avec leur identifiant entre accolades, jamais en recopiant le chiffre) :\n"
            f"{fact_lines}\n\nPASSAGES :\n{passage_lines}")


def answer_question(company: str, fiscal_year: int, extraction: pd.DataFrame, retriever,
                    llm: LLM | None, question: str = DEFAULT_QUESTION, k: int = 4,
                    controls: pd.DataFrame | None = None) -> Answer:
    facts = build_facts(extraction, company, fiscal_year)
    query = f"{question} {RETRIEVAL_HINT}" if type(retriever).__name__ == "TfidfRetriever" else question
    hits = retriever.search(query, company, fiscal_year, k=k)
    warnings = []
    if controls is not None and len(controls):
        slug = slugify(company)
        mine = controls[controls["fact_ids"].fillna("").str.contains(f"_{slug}_")]
        for _, c in mine[mine["code"] != "unite_deduite"].iterrows():
            warnings.append(f"Contrôle ({c['niveau']}) : {c['message']}")
        if (mine["code"] == "unite_deduite").any():
            warnings.append("Contrôle (alerte) : unité non écrite dans les tableaux, déduite "
                            "des centimes (montants en dirhams). À confirmer.")

    draft, mode = None, "modèle de texte (sans LLM)"
    if llm is not None:
        prompt = _user_prompt(question, company, fiscal_year, facts, hits)
        problems: list[str] = []
        for attempt in range(2):
            try:
                candidate = llm.complete(SYSTEM_PROMPT, prompt).strip()
            except Exception as exc:
                problems = [f"appel au LLM impossible ({exc})"]
                break
            problems = check_draft(candidate, facts, len(hits))
            if not problems:
                draft, mode = candidate, f"LLM ({llm.name}), réponse vérifiée"
                break
            prompt += ("\n\nTa réponse précédente a été refusée : " + " ; ".join(problems)
                       + ". Réécris-la en respectant les règles.")
        if draft is None:
            mode = "modèle de texte (réponse du LLM refusée)"
            warnings.append("Réponse du LLM refusée par la vérification : " + " ; ".join(problems))
    if draft is None:
        draft = template_draft(company, fiscal_year, facts)

    used = [facts[i] for i in dict.fromkeys(_PLACEHOLDER.findall(draft)) if i in facts]
    return Answer(company, fiscal_year, question, fill(draft, facts), mode, used, hits, warnings)
