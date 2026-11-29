"""Schéma d'une valeur extraite d'un rapport annuel.

Principe : on garde TOUJOURS la valeur brute telle qu'elle figure dans le PDF
(libellé, texte du montant, unité, page, ligne, colonne) à côté de la valeur
normalisée en dirhams. Un JSON peut être parfaitement valide tout en contenant
le montant de la colonne voisine : seule la traçabilité permet de le vérifier.
"""

from __future__ import annotations

import re
import unicodedata
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

from .indicators import INDICATORS
from .numbers import parse_amount


class Scope(str, Enum):
    CONSOLIDE = "consolide"
    SOCIAL = "social"


class Statement(str, Enum):
    BILAN = "bilan"
    COMPTE_DE_RESULTAT = "compte_de_resultat"


class Method(str, Enum):
    REGLES = "regles"      # extraction par règles (libellés connus)
    LLM = "llm"            # libellé reconnu par un LLM
    MANUEL = "manuel"      # saisie ou correction humaine


class Stage(str, Enum):
    AUTOMATIQUE = "automatique"    # résultat brut de l'outil
    APRES_REVUE = "apres_revue"    # après validation ou correction par l'analyste


def slugify(text: str) -> str:
    """'Jet Contractors' -> 'JET_CONTRACTORS' (sert à construire les identifiants)."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^A-Z0-9]+", "_", text.upper()).strip("_")


class ExtractedValue(BaseModel):
    """Une valeur d'indicateur pour une société et un exercice, avec sa preuve."""

    # Ce que la valeur représente
    company: str
    fiscal_year: int = Field(ge=2000, le=2100)
    indicator: str
    scope: Scope = Scope.CONSOLIDE
    statement: Statement

    # Ce que dit exactement le rapport (preuve)
    raw_label: str = Field(description="Libellé de la ligne tel qu'écrit dans le rapport")
    raw_value: str = Field(description="Texte du montant tel qu'écrit dans le rapport")
    unit_raw: str | None = Field(default=None, description="Mention d'unité trouvée, ex. 'En KMAD'")
    unit_multiplier: float | None = Field(default=None, description="1, 1e3, 1e6 ou 1e9")
    unit_inferred: bool = Field(
        default=False,
        description="True si aucune unité n'est écrite et qu'elle a été déduite (ex. montants avec centimes)")
    source_file: str
    page: int = Field(ge=1, description="Numéro de page dans le PDF (1 = première page)")
    row_text: str = Field(description="Texte complet de la ligne du tableau")
    column_header: str = Field(description="En-tête de la colonne lue, ex. '2025'")

    # Valeur normalisée et méthode
    value_mad: float | None = Field(default=None, description="Montant en dirhams")
    method: Method = Method.REGLES
    stage: Stage = Stage.AUTOMATIQUE
    note: str | None = None

    @field_validator("indicator")
    @classmethod
    def _known_indicator(cls, value: str) -> str:
        if value not in INDICATORS:
            raise ValueError(f"Indicateur inconnu : {value}")
        return value

    @field_validator("unit_multiplier")
    @classmethod
    def _known_multiplier(cls, value: float | None) -> float | None:
        if value is not None and value not in (1.0, 1e3, 1e6, 1e9):
            raise ValueError(f"Multiplicateur d'unité inattendu : {value}")
        return value

    @model_validator(mode="after")
    def _compute_value(self) -> "ExtractedValue":
        """Calcule la valeur en dirhams à partir du texte brut et de l'unité."""
        amount = parse_amount(self.raw_value)
        if self.value_mad is None and amount is not None and self.unit_multiplier is not None:
            self.value_mad = amount * self.unit_multiplier
        return self

    @property
    def fact_id(self) -> str:
        """Identifiant stable utilisé dans la note : ex. 'CA_SGTM_2025'.

        Le LLM écrit ces identifiants ; le code les remplace par les chiffres.
        Le modèle ne peut donc ni inventer un chiffre, ni inverser deux exercices.
        """
        return f"{self.indicator}_{slugify(self.company)}_{self.fiscal_year}"
