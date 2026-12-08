"""Gemeinsame Einrichtung: Wurzelordner im Importpfad, eine Mini-Instanz von Hand (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def blinker_grid():
    """Blinker waagerecht in der Mitte eines 5 x 5 Torus (von Hand: nach einem Schritt senkrecht, nach zwei Schritten wieder waagerecht)."""
    from refs import to_grid

    return to_grid({(2, 1), (2, 2), (2, 3)}, 5, 5)
