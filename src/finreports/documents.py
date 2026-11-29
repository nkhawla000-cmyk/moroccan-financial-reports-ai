"""Découpage des rapports annuels en passages (chunks) pour le RAG.

Chaque passage garde ses métadonnées : société, exercice du rapport, fichier,
page et demi-page. Les rapports sont souvent mis en page en "doubles pages"
(deux pages imprimées côte à côte sur une page PDF) : on lit chaque moitié
séparément pour garder l'ordre de lecture.

Ces métadonnées servent à FILTRER la recherche : une question sur TGCC ne
doit jamais remonter un passage du rapport de SGTM.

Nettoyage avant découpage :
- les lignes répétées sur beaucoup de pages (menu de navigation, pied de page)
  sont retirées, sinon elles se retrouvent dans tous les passages ;
- les lignes qui ne sont que des chiffres (cellules de tableaux) sont retirées :
  les chiffres officiels viennent de l'extraction des états financiers, le RAG
  sert à retrouver les EXPLICATIONS écrites par l'entreprise.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

CHUNK_SIZE = 1000          # caractères
CHUNK_OVERLAP = 150        # recouvrement entre deux passages consécutifs
MIN_ZONE_CHARS = 200       # on ignore les zones presque vides (titres, photos)
MIN_PASSAGE_CHARS = 120
MAX_DIGIT_SHARE = 0.25     # au-delà, le passage reste un tableau : pas une explication
BOILERPLATE_SHARE = 0.20   # une ligne présente sur 20 % des zones est du décor


@dataclass
class Passage:
    company: str
    fiscal_year: int
    source_file: str
    page: int
    half: str          # "gauche", "droite" ou "page"
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source_file}, page {self.page} ({self.half})"


def _split(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Découpe en passages d'environ `size` caractères, en coupant de préférence
    entre deux paragraphes, puis entre deux phrases (même idée que le
    RecursiveCharacterTextSplitter de LangChain)."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > size * 0.5:
                end = start + cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def _digit_share(text: str) -> float:
    visible = [c for c in text if not c.isspace()]
    return sum(c.isdigit() for c in visible) / max(len(visible), 1)


def _line_key(line: str) -> str:
    """Forme normalisée d'une ligne pour repérer le décor répété
    (« Rapport financier annuel 2025 I 64 » et « … I 65 » ont la même clé)."""
    return re.sub(r"\d+", "#", line.strip().lower())


UNIT_WORDS = {"dh", "dhs", "mad", "kmad", "mdh", "mdhs", "kdh", "md", "mds", "mrd", "m", "k", "x"}


def _words(line: str) -> list[str]:
    return [w for w in re.findall(r"[^\W\d_]+", line.lower()) if w not in UNIT_WORDS]


def _is_numeric_line(line: str) -> bool:
    """Cellule de tableau : des montants, des %, des unités, mais aucun mot."""
    return not _words(line)


def _drop_label_columns(lines: list[str]) -> list[str]:
    """Retire les colonnes de libellés de tableaux : au moins 3 lignes courtes
    (moins de 5 mots, sans ponctuation de phrase) qui se suivent. Un titre isolé
    ou une puce courte au milieu d'un paragraphe est conservé."""
    def short(l: str) -> bool:
        return len(_words(l)) < 5 and not l.rstrip().endswith((".", ";", ":", ","))
    keep = [True] * len(lines)
    run: list[int] = []
    for i, line in enumerate(lines + ["__fin__ de la page, ligne longue pour fermer la série."]):
        if not line.strip():
            continue                       # les lignes vides ne coupent pas une série
        if i < len(lines) and short(line):
            run.append(i)
            continue
        if len(run) >= 3:
            for j in run:
                keep[j] = False
        run = []
    return [l for l, k in zip(lines, keep) if k]


def _zone_texts(pdf_path: Path) -> list[tuple[int, str, str]]:
    """(page, zone, texte) pour chaque page ou demi-page du rapport."""
    with pdfplumber.open(pdf_path) as pdf:
        sizes = [(p.width, p.height) for p in pdf.pages]
        spread_width = max(w for w, _ in sizes)
        height = max(h for _, h in sizes)
        if shutil.which("pdftotext"):
            # poppler reconstruit bien l'ordre de lecture des colonnes de texte.
            half = spread_width / 2
            left, right = (
                subprocess.run(
                    ["pdftotext", "-q", "-enc", "UTF-8", "-x", str(int(x)), "-y", "0",
                     "-W", str(int(half) + 1), "-H", str(int(height) + 1), str(pdf_path), "-"],
                    capture_output=True, text=True, check=True,
                ).stdout.split("\f")
                for x in (0, half)
            )
            get = lambda i, side: (left if side == 0 else right)[i] if i < len(left) else ""
        else:
            # Repli : pdfplumber, moins bon sur les pages à plusieurs colonnes.
            def get(i, side):
                page = pdf.pages[i]
                x0 = 0 if side == 0 else page.width / 2
                x1 = page.width / 2 if (side == 0 and page.width > page.height) else page.width
                return page.crop((x0, 0, x1, page.height)).extract_text() or ""
        zones = []
        for i, (w, h) in enumerate(sizes):
            sides = [(0, "gauche"), (1, "droite")] if w > h else [(0, "page")]
            for side, name in sides:
                zones.append((i + 1, name, get(i, side)))
        return zones


def _clean(zones: list[tuple[int, str, str]]) -> list[tuple[int, str, str]]:
    counts = Counter()
    for _, _, text in zones:
        counts.update({_line_key(l) for l in text.splitlines() if l.strip()})
    limit = max(5, BOILERPLATE_SHARE * len(zones))
    boilerplate = {k for k, n in counts.items() if n >= limit}
    cleaned = []
    for page, zone, text in zones:
        lines = [l for l in text.splitlines()
                 if not l.strip() or (_line_key(l) not in boilerplate and not _is_numeric_line(l))]
        lines = _drop_label_columns(lines)
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        cleaned.append((page, zone, text))
    return cleaned


def report_passages(pdf_path: Path, company: str, fiscal_year: int) -> list[Passage]:
    passages: list[Passage] = []
    for page, zone, text in _clean(_zone_texts(pdf_path)):
        if len(text) < MIN_ZONE_CHARS:
            continue
        for chunk in _split(text):
            if len(chunk) >= MIN_PASSAGE_CHARS and _digit_share(chunk) <= MAX_DIGIT_SHARE:
                passages.append(Passage(company, fiscal_year, pdf_path.name, page, zone, chunk))
    return passages


def save_passages(passages: list[Passage], path: Path) -> None:
    import json
    from dataclasses import asdict

    Path(path).write_text("\n".join(json.dumps(asdict(p), ensure_ascii=False) for p in passages),
                          encoding="utf-8")


def load_passages(path: Path) -> list[Passage]:
    import json

    return [Passage(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
