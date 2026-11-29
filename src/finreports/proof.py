"""Images de preuve : la page du PDF d'où vient un chiffre ou un passage.

Pour un chiffre, on surligne le montant tel qu'il est écrit dans le rapport
(raw_value) : l'utilisateur vérifie d'un coup d'œil que l'outil n'a rien inventé.

Piège rencontré : certaines pages contiennent plusieurs copies invisibles du
même texte, décalées (rapport Jet Contractors, page 60). On ne surligne donc
que les occurrences réellement visibles sur l'image rendue de la page.
"""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber

HIGHLIGHT_FILL = (255, 214, 0, 70)
HIGHLIGHT_STROKE = (214, 40, 40)
VISIBLE_INK_SHARE = 0.08   # part minimale de pixels foncés pour qu'un texte soit visible


def _half_box(page, half: str | None) -> tuple[float, float, float, float]:
    if page.width > page.height and half in ("gauche", "droite"):
        middle = page.width / 2
        return (0, 0, middle, page.height) if half == "gauche" else (middle, 0, page.width, page.height)
    return (0, 0, page.width, page.height)


def _ink(image, match: dict, scale: float) -> float:
    """Part de pixels foncés là où le texte a été trouvé : ~0 si la copie est invisible."""
    left, right = int(match["x0"] * scale), int(match["x1"] * scale)
    top, bottom = int(match["top"] * scale), int(match["bottom"] * scale)
    if right <= left or bottom <= top:
        return 0.0
    pixels = list(image.crop((left, top, right, bottom)).convert("L").getdata())
    return sum(p < 140 for p in pixels) / max(len(pixels), 1)


def _visible_matches(image, matches: list[dict], scale: float) -> list[dict]:
    """Garde, parmi des occurrences qui se chevauchent, celle qui est la mieux dessinée."""
    scored = sorted(((_ink(image, m, scale), m) for m in matches), key=lambda t: t[0], reverse=True)
    kept: list[dict] = []
    for ink, m in scored:
        if ink < VISIBLE_INK_SHARE:
            break
        overlaps = any(abs(k["top"] - m["top"]) < 3 and m["x0"] < k["x1"] and k["x0"] < m["x1"] for k in kept)
        if not overlaps:
            kept.append(m)
    return kept


def page_image(pdf_path: Path, page_number: int, half: str | None = None,
               highlights: list[str] | tuple[str, ...] = (), resolution: int = 110):
    """Image PIL d'une page (ou demi-page), avec les textes `highlights` encadrés.

    Si `half` n'est pas donné sur une double page, on garde la moitié qui
    contient le premier texte surligné."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_number - 1]
        matches = []
        for text in highlights:
            pattern = r"\s*".join(re.escape(part) for part in text.split())
            matches.extend(page.search(pattern, regex=True, return_chars=False))
        if matches:
            rendered = page.to_image(resolution=resolution).original
            matches = _visible_matches(rendered, matches, resolution / 72)
        if half is None and page.width > page.height and matches:
            half = "gauche" if matches[0]["x0"] < page.width / 2 else "droite"
        box = _half_box(page, half)
        image = page.crop(box).to_image(resolution=resolution)
        for m in matches:
            if not box[0] <= m["x0"] < box[2]:
                continue
            image.draw_rect((m["x0"] - 3, m["top"] - 2, m["x1"] + 3, m["bottom"] + 2),
                            fill=HIGHLIGHT_FILL, stroke=HIGHLIGHT_STROKE, stroke_width=2)
        return image.annotated
