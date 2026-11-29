"""Détection de l'unité d'un tableau financier.

Les tableaux indiquent leur unité dans l'en-tête ou juste au-dessus :
"En milliers de dirhams", "KMAD", "En MDH", "En millions de MAD"...
Une erreur d'unité multiplie ou divise un montant par 1 000 : c'est
l'erreur la plus grave et la plus fréquente, d'où ce module dédié.

Attention : au Maroc, "MDH" signifie millions de dirhams et "KDH" milliers.
"""

from __future__ import annotations

import re
import unicodedata

# Ordre important : on teste les plus grandes unités en premier.
_UNIT_PATTERNS: list[tuple[float, str, re.Pattern[str]]] = [
    (1e9, "milliards de dirhams",
     re.compile(r"milliards?\s+de\s+(dirhams|dh|mad)|\bmrds?\s*(dh|mad)\b")),
    (1e6, "millions de dirhams",
     re.compile(r"millions?\s+de\s+(dirhams|dh|mad)|\bm\s?mad\b|\bmdhs?\b|\bmmdh\b")),
    (1e3, "milliers de dirhams",
     re.compile(r"milliers?\s+de\s+(dirhams|dh|mad)|\bk\s?mad\b|\bkdhs?\b")),
    (1.0, "dirhams",
     re.compile(r"\ben\s+(dirhams|dhs?|mad)\b|\bmontants?\s+en\s+(dirhams|dhs?|mad)\b")),
]


def _normalize(text: str) -> str:
    """Minuscules, sans accents, espaces simples."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text.lower())


def detect_unit(text: str | None) -> tuple[float, str] | None:
    """Renvoie (multiplicateur, libellé) si une unité est reconnue, sinon None.

    >>> detect_unit("Montants en milliers de dirhams")
    (1000.0, 'milliers de dirhams')
    >>> detect_unit("En MDH")
    (1000000.0, 'millions de dirhams')
    """
    if not text:
        return None
    normalized = _normalize(text)
    for multiplier, label, pattern in _UNIT_PATTERNS:
        if pattern.search(normalized):
            return multiplier, label
    return None
