"""Définition des indicateurs extraits.

Chaque indicateur a une définition écrite : un même mot ("résultat",
"trésorerie") peut désigner plusieurs lignes différentes dans un rapport.
Ces définitions sont des choix documentés, pas des évidences.

Version 1 : cinq indicateurs + deux lignes de contrôle (total actif, total passif),
lus dans les comptes CONSOLIDÉS. Les trois sociétés de la V1 (SGTM, TGCC,
Jet Contractors) établissent leurs comptes consolidés selon les normes
marocaines (méthodologie du CNC, avis n° 5) : bilan, compte de produits et
charges (CPC), avec les intitulés du plan comptable marocain.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Indicator:
    code: str
    name: str
    statement: str  # "bilan" ou "compte_de_resultat"
    definition: str
    # Expressions régulières acceptées pour le libellé, de la plus précise à la plus
    # générale. Elles sont comparées au libellé normalisé (minuscules, sans accents,
    # apostrophes et tirets uniformisés).
    label_patterns: tuple[str, ...]
    # Mots qui, s'ils apparaissent dans le libellé, excluent la ligne.
    exclude_words: tuple[str, ...] = field(default_factory=tuple)
    # Côté du bilan où chercher ("actif", "passif"), None pour le CPC.
    side: str | None = None
    # Ligne utilisée seulement pour les contrôles, pas affichée dans la note.
    control_only: bool = False


INDICATORS: dict[str, Indicator] = {
    "CA": Indicator(
        code="CA",
        name="Chiffre d'affaires",
        statement="compte_de_resultat",
        definition="Chiffre d'affaires consolidé de l'exercice, tel qu'il figure au CPC consolidé.",
        label_patterns=(r"chiffres? d'affaires",),
        exclude_words=("variation", "evolution", "dont"),
    ),
    "REX": Indicator(
        code="REX",
        name="Résultat d'exploitation",
        statement="compte_de_resultat",
        definition=(
            "Résultat d'exploitation consolidé (produits moins charges d'exploitation). "
            "Certaines sociétés l'appellent « résultat opérationnel » : on retient alors "
            "cette ligne, mais jamais le « résultat opérationnel avant amortissement » "
            "(proche de l'EBITDA) ni un résultat « courant »."
        ),
        label_patterns=(r"resultat d'exploitation", r"resultat operationnel"),
        exclude_words=("courant", "avant", "variation"),
    ),
    "RN": Indicator(
        code="RN",
        name="Résultat net de l'ensemble consolidé",
        statement="compte_de_resultat",
        definition=(
            "Résultat net de l'ensemble consolidé, avant partage entre part du groupe "
            "et intérêts minoritaires."
        ),
        label_patterns=(r"resultat net de l'ensemble consolide", r"resultat net consolide",
                        r"resultat net \(total produits", r"^resultat net$"),
        exclude_words=("part du groupe", "minoritaires", "non controlant", "par action",
                       "instance", "sociétés integrees", "societes integrees"),
    ),
    "CP": Indicator(
        code="CP",
        name="Capitaux propres de l'ensemble consolidé",
        statement="bilan",
        definition="Total des capitaux propres, y compris intérêts minoritaires.",
        label_patterns=(r"capitaux propres de l'ensemble", r"total des capitaux propres",
                        r"total capitaux propres"),
        exclude_words=("part du groupe", "et passif", "assimiles", "dont"),
        side="passif",
    ),
    "TRESO": Indicator(
        code="TRESO",
        name="Trésorerie actif",
        statement="bilan",
        definition=(
            "Trésorerie inscrite à l'actif du bilan consolidé (banques, caisse, chèques à "
            "encaisser). Les valeurs mobilières de placement, présentées à part, ne sont "
            "pas incluses."
        ),
        label_patterns=(r"tresorerie - actif", r"tresorerie actif", r"^tresorerie$"),
        exclude_words=("passif", "nette", "variation"),
        side="actif",
    ),
    "TOTAL_ACTIF": Indicator(
        code="TOTAL_ACTIF",
        name="Total actif",
        statement="bilan",
        definition="Total de l'actif du bilan consolidé (sert au contrôle actif = passif).",
        label_patterns=(r"^total actif$", r"total de l'actif", r"total gen(e)?ral"),
        side="actif",
        control_only=True,
    ),
    "TOTAL_PASSIF": Indicator(
        code="TOTAL_PASSIF",
        name="Total passif",
        statement="bilan",
        definition="Total des capitaux propres et passifs (sert au contrôle actif = passif).",
        label_patterns=(r"^total passif$", r"total du passif", r"total gen(e)?ral"),
        side="passif",
        control_only=True,
    ),
}

# Indicateurs affichés dans la démo (hors lignes de contrôle).
DISPLAY_INDICATORS = [code for code, ind in INDICATORS.items() if not ind.control_only]
