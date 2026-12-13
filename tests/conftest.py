"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import qsg_constants as C  # noqa: E402
import qsg_probleme as P  # noqa: E402


@pytest.fixture
def pfad():
    """Handbeispiel A: Pfad 1-2-3 mit Gewichten 3, 4, 3. Handrechnung: opt = -6 bei {1, 3}, A* = max((-6+7)/1, (-6+10)/2) = 2."""
    return P.HAND[C.HAND_NAMEN[0]]


@pytest.fixture
def kante():
    """Handbeispiel D: eine Kante, beide Gewichte 1: opt = -1, A* = 1."""
    return P.HAND[C.HAND_NAMEN[3]]
