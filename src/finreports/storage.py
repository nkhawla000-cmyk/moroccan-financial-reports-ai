"""Stockage des valeurs extraites dans une base SQLite.

SQLite est inclus dans Python : aucune installation, un seul fichier
(data/processed/finreports.db) facile à partager et à interroger en SQL.
Chaque exécution de l'extraction reçoit un run_id, pour pouvoir comparer
les versions de l'outil entre elles.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pandas as pd

from .evaluation import to_dataframe
from .schema import ExtractedValue

TABLE = "extracted_values"


def new_run_id(label: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{label}"


def save_values(values: list[ExtractedValue], db_path: str, run_id: str,
                statuses: dict[str, str] | None = None) -> int:
    """Ajoute les valeurs d'une exécution à la base. Renvoie le nombre de lignes écrites."""
    frame = to_dataframe(values)
    if frame.empty:
        return 0
    frame["run_id"] = run_id
    frame["control_status"] = frame["fact_id"].map(statuses or {}).fillna("ok")
    with sqlite3.connect(db_path) as conn:
        frame.to_sql(TABLE, conn, if_exists="append", index=False)
    return len(frame)


def load_values(db_path: str, run_id: str | None = None) -> pd.DataFrame:
    query = f"SELECT * FROM {TABLE}"
    params: tuple = ()
    if run_id:
        query += " WHERE run_id = ?"
        params = (run_id,)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)
