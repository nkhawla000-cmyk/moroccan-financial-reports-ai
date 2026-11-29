"""Lecture des tableaux financiers dans les pages PDF.

Les états financiers des rapports annuels ne sont pas de "vrais" tableaux :
ce sont des mots placés à des coordonnées (x, y) sur la page. Ce module
reconstruit les lignes et les colonnes à partir de ces coordonnées :

1. on ne garde que les mots de la zone du tableau (une page contient souvent
   deux tableaux côte à côte : bilan actif / bilan passif, CPC / flux) ;
2. on regroupe les mots en lignes (même hauteur sur la page) ;
3. on repère les colonnes de montants grâce au bord droit des nombres,
   alignés à droite dans les rapports ;
4. pour chaque ligne : libellé à gauche, un montant par colonne.

Cas réel rencontré : dans un rapport, le tableau du bilan actif est présent
18 fois dans la couche texte de la page (copies superposées, invisibles à
l'écran). On détecte ces répétitions et on ne garde qu'une copie.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pdfplumber

from .numbers import parse_amount

LINE_TOLERANCE = 2.5        # écart vertical max (pt) entre mots d'une même ligne
CLUSTER_GAP = 6.0           # écart horizontal max (pt) entre morceaux d'un même montant
COLUMN_EDGE_TOLERANCE = 6.0 # écart max (pt) entre bords droits d'une même colonne
SIGN_MARGIN = 120.0         # un signe "-" peut être aligné à gauche de la colonne

_NUMERIC = re.compile(r"^[\(\-−–]?\d[\d.,]*\)?$")
_DASH = {"-", "−", "–", "—"}
_THOUSANDS_DOTS = re.compile(r"^\(?-?\d{1,3}(\.\d{3})+(,\d+)?\)?$")


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float


@dataclass
class Cell:
    raw: str                 # texte du montant tel que lu, ex. "(1 934)"
    value: float | None      # montant dans l'unité du tableau
    x1: float


@dataclass
class Row:
    page: int
    top: float
    label: str
    cells: list[Cell | None]          # une case par colonne (None = vide)
    text: str = ""                    # texte complet de la ligne, pour la traçabilité


@dataclass
class Table:
    page: int
    rows: list[Row]
    column_edges: list[float]
    column_headers: list[str]
    region_text: str
    duplicated_layer_removed: bool = False
    words_count: int = 0
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Mots de la page, avec suppression des copies superposées
# ---------------------------------------------------------------------------

def _remove_repeated_copies(chars: list[dict]) -> tuple[list[dict], bool]:
    """Si un bloc de caractères est répété plusieurs fois à l'identique dans le flux
    de la page (même texte, même hauteur), ne garde que la première copie."""
    text = "".join(c["text"] for c in chars)
    probe_len = 40
    for start in range(0, max(len(text) - probe_len, 0), 400):
        probe = text[start:start + probe_len]
        if probe.strip() == "" or len(set(probe)) < 8:
            continue
        positions = [m.start() for m in re.finditer(re.escape(probe), text)]
        if len(positions) < 3:
            continue
        period = positions[1] - positions[0]
        if any(b - a != period for a, b in zip(positions, positions[1:])):
            continue
        # Début réel du bloc répété : on remonte tant que la copie suivante est identique.
        base = positions[0]
        while (base > 0 and chars[base - 1]["text"] == chars[base - 1 + period]["text"]
               and abs(chars[base - 1]["top"] - chars[base - 1 + period]["top"]) < 0.5):
            base -= 1
        copies = len(positions)
        end = base + copies * period
        kept = chars[:base + period] + chars[end:]
        return kept, True
    return chars, False


def page_words(pdf: pdfplumber.PDF, page_number: int) -> tuple[list[Word], bool]:
    """Mots d'une page (numérotation à partir de 1), copies superposées retirées."""
    page = pdf.pages[page_number - 1]
    kept_chars, deduplicated = _remove_repeated_copies(list(page.chars))
    keep_ids = {id(c) for c in kept_chars}
    filtered = page.filter(lambda obj: obj.get("object_type") != "char" or id(obj) in keep_ids)
    words = filtered.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False)
    return [Word(w["text"], w["x0"], w["x1"], w["top"]) for w in words
            if 0 <= w["top"] <= page.height], deduplicated


# ---------------------------------------------------------------------------
# 2. Lignes et montants
# ---------------------------------------------------------------------------

def _group_lines(words: list[Word]) -> list[list[Word]]:
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: (w.top, w.x0)):
        if lines and abs(w.top - lines[-1][0].top) <= LINE_TOLERANCE:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w.x0) for line in lines]


def _is_note_reference(text: str) -> bool:
    """'6.5', '6.1.a', '3.3.f' : renvoi vers une note annexe, pas un montant."""
    if "." not in text or _THOUSANDS_DOTS.match(text):
        return False
    return bool(re.match(r"^\d{1,2}(\.\d{1,2})*(\.[a-z])?$|^\d{1,2}\.\d{1,2}\.?[a-z]?$", text))


def _is_amount_piece(text: str) -> bool:
    return (text in _DASH or bool(_NUMERIC.match(text))) and not _is_note_reference(text)


def _clusters(words: list[Word]) -> list[list[Word]]:
    """Regroupe les morceaux d'un même montant ("15", "165", "454" -> "15 165 454")."""
    groups: list[list[Word]] = []
    for w in words:
        if groups and w.x0 - groups[-1][-1].x1 <= CLUSTER_GAP and groups[-1][-1].text not in _DASH:
            groups[-1].append(w)
        else:
            groups.append([w])
    return groups


def _join(pieces: list[Word]) -> str:
    """Recolle les morceaux : collés si l'écart est quasi nul, sinon avec une espace."""
    out = pieces[0].text
    for prev, cur in zip(pieces, pieces[1:]):
        out += ("" if cur.x0 - prev.x1 < 0.8 else " ") + cur.text
    return out


def _digits(pieces: list[Word]) -> int:
    return sum(ch.isdigit() for w in pieces for ch in w.text)


# ---------------------------------------------------------------------------
# 3. Colonnes et tableau
# ---------------------------------------------------------------------------

def _amount_part(line: list[Word]) -> list[Word]:
    """Morceaux de montants en fin de ligne (après le libellé)."""
    tail: list[Word] = []
    for w in reversed(line):
        if _is_amount_piece(w.text):
            tail.append(w)
        else:
            break
    return list(reversed(tail))


def _column_edges(lines: list[list[Word]]) -> list[float]:
    """Bords droits des colonnes de montants (les montants sont alignés à droite)."""
    edges: list[float] = []
    for line in lines:
        for group in _clusters(_amount_part(line)):
            if _digits(group) >= 3:
                edges.append(group[-1].x1)
    edges.sort()
    clusters: list[list[float]] = []
    for e in edges:
        if clusters and e - clusters[-1][-1] <= COLUMN_EDGE_TOLERANCE:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    support = max(3, int(0.15 * sum(len(c) for c in clusters) / max(len(clusters), 1)))
    return [max(c) for c in clusters if len(c) >= support]


def _assign_cells(line: list[Word], edges: list[float]) -> tuple[list[Word], list[Cell | None]]:
    """Sépare le libellé et les montants, et place chaque montant dans sa colonne."""
    first_start = edges[0] - SIGN_MARGIN if edges else float("inf")
    pieces = [w for w in _amount_part(line) if w.x1 > first_start]
    piece_ids = {id(w) for w in pieces}
    label_words = [w for w in line if id(w) not in piece_ids]

    per_column: list[list[list[Word]]] = [[] for _ in edges]
    for group in _clusters(pieces):
        right = group[-1].x1
        for i, edge in enumerate(edges):
            low = edges[i - 1] + COLUMN_EDGE_TOLERANCE if i else first_start
            if low < right <= edge + COLUMN_EDGE_TOLERANCE:
                per_column[i].append(group)
                break
        else:
            label_words.extend(group)  # hors colonnes : on le laisse dans le libellé

    cells: list[Cell | None] = []
    for groups in per_column:
        if not groups:
            cells.append(None)
            continue
        numbers = [g for g in groups if not (len(g) == 1 and g[0].text in _DASH)]
        if not numbers:
            cells.append(Cell(raw="-", value=None, x1=groups[-1][-1].x1))
            continue
        number = numbers[-1]
        raw = _join(number)
        value = parse_amount(raw)
        # Signe "-" isolé à gauche du nombre, dans la même colonne : montant négatif.
        if len(groups) > len(numbers) and value is not None and value > 0:
            raw = "- " + raw
            value = -value
        cells.append(Cell(raw=raw, value=value, x1=number[-1].x1))
    label_words.sort(key=lambda w: w.x0)
    return label_words, cells


def _headers(lines: list[list[Word]], edges: list[float], first_amount_top: float) -> list[str]:
    """En-tête de chaque colonne : mots situés au-dessus des montants, dans la colonne."""
    headers = []
    for i, edge in enumerate(edges):
        low = edges[i - 1] + COLUMN_EDGE_TOLERANCE if i else edge - 110
        words = [w for line in lines for w in line
                 if w.top < first_amount_top - 1 and low < (w.x0 + w.x1) / 2 <= edge + 10
                 and re.search(r"\d{4}|exercice|precedent|précédent|note", w.text, re.I)]
        headers.append(" ".join(w.text for w in sorted(words, key=lambda w: (w.top, w.x0))[-3:]))
    return headers


def read_table(pdf: pdfplumber.PDF, page_number: int,
               x_range: tuple[float, float], y_range: tuple[float, float] = (0, 10_000)) -> Table:
    """Reconstruit le tableau situé dans la zone (x_range, y_range) d'une page."""
    words, deduplicated = page_words(pdf, page_number)
    zone = [w for w in words
            if x_range[0] <= w.x0 and w.x1 <= x_range[1] and y_range[0] <= w.top <= y_range[1]]
    lines = _group_lines(zone)
    edges = _column_edges(lines)

    rows: list[Row] = []
    first_amount_top = None
    for line in lines:
        label_words, cells = _assign_cells(line, edges)
        if not any(c is not None for c in cells):
            continue
        # Première vraie ligne de montants (au moins 5 chiffres) : les en-têtes sont au-dessus.
        if first_amount_top is None and any(
                c is not None and sum(ch.isdigit() for ch in c.raw) >= 5 for c in cells):
            first_amount_top = line[0].top
        rows.append(Row(page=page_number, top=line[0].top,
                        label=" ".join(w.text for w in label_words), cells=cells,
                        text=" ".join(w.text for w in line)))

    return Table(
        page=page_number, rows=rows, column_edges=edges,
        column_headers=_headers(lines, edges, first_amount_top or 0),
        region_text=" ".join(w.text for w in zone),
        duplicated_layer_removed=deduplicated, words_count=len(zone),
    )
