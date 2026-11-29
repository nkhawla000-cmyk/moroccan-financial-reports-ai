import pytest

from finreports.numbers import parse_amount
from finreports.units import detect_unit


@pytest.mark.parametrize("text, expected", [
    ("1 234 567", 1234567.0),
    ("1 234 567", 1234567.0),      # espaces insécables
    ("1 234", 1234.0),                    # espace fine insécable
    ("(12 345)", -12345.0),                    # parenthèses = négatif
    ("-12 345", -12345.0),
    ("−12 345", -12345.0),                # signe moins unicode
    ("1 234,5", 1234.5),                       # virgule décimale
    ("1.234.567", 1234567.0),                  # points comme séparateurs de milliers
    ("1.234,56", 1234.56),
    ("0", 0.0),
])
def test_parse_amount_valid(text, expected):
    assert parse_amount(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [None, "", "-", "—", "n.d.", "12,5 %", "abc"])
def test_parse_amount_not_an_amount(text):
    assert parse_amount(text) is None


@pytest.mark.parametrize("text, multiplier", [
    ("Montants en milliers de dirhams", 1e3),
    ("En KMAD", 1e3),
    ("(en KDH)", 1e3),
    ("En millions de dirhams", 1e6),
    ("En MDH", 1e6),
    ("En MMAD", 1e6),
    ("En milliards de dirhams", 1e9),
    ("Montants en dirhams", 1.0),
])
def test_detect_unit(text, multiplier):
    assert detect_unit(text)[0] == multiplier


def test_detect_unit_unknown():
    assert detect_unit("Bilan consolidé au 31 décembre 2025") is None
