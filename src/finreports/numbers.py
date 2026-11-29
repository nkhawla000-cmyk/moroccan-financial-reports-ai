"""Lecture des montants tels qu'ils sont écrits dans les rapports annuels.

Les rapports marocains en français écrivent les nombres ainsi :
    "1 234 567"     espaces (souvent insécables) comme séparateur de milliers
    "1 234,5"       virgule comme séparateur décimal
    "(12 345)"      parenthèses pour un montant négatif
    "-" ou "—"      montant nul ou non renseigné

On renvoie None quand le texte n'est pas un montant exploitable :
c'est l'appelant qui décide ce que signifie une case vide.
"""

from __future__ import annotations

import re

# Espaces que l'on rencontre dans les PDF : normal, insécable, fine insécable, fine.
_SPACES = [" ", " ", " ", " "]
# Signes "moins" possibles : tiret, signe moins unicode, tiret demi-cadratin.
_MINUS_SIGNS = ["-", "−", "–"]
_EMPTY_MARKERS = {"", "-", "–", "—", "−", "n.d.", "nd", "n/a", "na"}
_THOUSANDS_WITH_DOTS = re.compile(r"^\d{1,3}(\.\d{3})+$")


def parse_amount(text: str | None) -> float | None:
    """Convertit le texte d'une cellule en nombre (float), ou None.

    >>> parse_amount("1 234 567")
    1234567.0
    >>> parse_amount("(12 345)")
    -12345.0
    >>> parse_amount("1 234,5")
    1234.5
    """
    if text is None:
        return None

    cleaned = str(text).strip()
    if cleaned.lower() in _EMPTY_MARKERS:
        return None
    if "%" in cleaned:
        # Un pourcentage n'est pas un montant en dirhams.
        return None

    negative = False
    # Parenthèses : convention comptable pour un montant négatif.
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1].strip()

    for minus in _MINUS_SIGNS:
        if cleaned.startswith(minus):
            negative = not negative
            cleaned = cleaned[len(minus):].strip()
            break

    for space in _SPACES:
        cleaned = cleaned.replace(space, "")

    if "," in cleaned and "." in cleaned:
        # "1.234,5" : le point sépare les milliers, la virgule les décimales.
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        # Format français : la virgule est toujours le séparateur décimal.
        cleaned = cleaned.replace(",", ".")
    elif "." in cleaned and _THOUSANDS_WITH_DOTS.match(cleaned):
        # "1.234.567" : les points séparent les milliers.
        cleaned = cleaned.replace(".", "")

    try:
        value = float(cleaned)
    except ValueError:
        return None
    return -value if negative else value
