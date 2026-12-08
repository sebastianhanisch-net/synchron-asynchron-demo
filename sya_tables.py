"""Zugriff auf die eingefrorenen Messtabellen `data/sya_tables.json` (Erzeuger: tools/sya_make_tables.py mit `--check`)."""

import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "sya_tables.json"


@lru_cache(maxsize=1)
def load_tables() -> dict:
    """Die Tabellen als Wörterbuch (leer, falls die Datei fehlt: die App zeigt dann nur, was live gerechnet wird)."""
    if not DATA.is_file():
        return {}
    return json.loads(DATA.read_text(encoding="utf-8"))
