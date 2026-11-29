import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finreports.schema import ExtractedValue, Statement  # noqa: E402


@pytest.fixture
def make_value():
    """Fabrique une valeur extraite minimale pour les tests."""

    def _make(indicator="CA", company="SGTM", year=2025, raw_value="1 000",
              multiplier=1e3, source="sgtm_2025.pdf", statement=None, **extra):
        if statement is None:
            statement = (Statement.BILAN if indicator in ("CP", "TRESO", "TOTAL_ACTIF", "TOTAL_PASSIF")
                         else Statement.COMPTE_DE_RESULTAT)
        return ExtractedValue(
            company=company, fiscal_year=year, indicator=indicator, statement=statement,
            raw_label=indicator, raw_value=raw_value, unit_raw="En milliers de dirhams",
            unit_multiplier=multiplier, source_file=source, page=10,
            row_text=f"{indicator} {raw_value}", column_header=str(year), **extra)

    return _make
