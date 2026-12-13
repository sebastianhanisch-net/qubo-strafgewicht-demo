"""Eingefrorene Messdaten (`daten/*.json`, erzeugt von `tools/qsg_make_tables.py` und `tools/qsg_make_suche.py`) und ihre Auswahl für die App."""

from __future__ import annotations

import json
import os
from fractions import Fraction
from functools import lru_cache

import qsg_constants as C

DATEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daten")


@lru_cache(maxsize=None)
def lade(name: str) -> dict:
    with open(os.path.join(DATEN, f"qsg_{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def faust() -> dict:
    return lade("faust")


def skala() -> dict:
    return lade("skala")


def entartung() -> dict:
    return lade("entartung")


def suche(problem: str) -> dict:
    """Suchkosten-Daten für einen Namen aus `C.SUCH_PROBLEME`."""
    return lade(f"suche_{C.SUCH_KEY[problem]}")


def such_zeile(d: dict, spec: str, algo: str, variante: str) -> dict:
    return next(z for z in d["zeilen"] if z["spec"] == spec and z["algo"] == algo and z["variante"] == variante)


def suche_abs() -> dict:
    """Ergänzung zu Experiment 4: Annealing bei 20 A* mit absoluter Temperatur (die der festen Einstellung bei 2 A*), je „mis“ und „bisect“ (`tools/qsg_make_abs.py`)."""
    return lade("suche_abs")


def noise_zeilen(problem: str, modell: str, sigma: str, fester_pegel: bool = False) -> list[tuple]:
    """(F, ok_sauber, Treffer, Standardfehler), aufsteigend in F, für die Auswahl der App. `fester_pegel`: Gegenprobe mit Rauschpegel σ·S statt σ·c_max (`daten/qsg_rauschen_s.json`)."""
    d = lade("rauschen_s" if fester_pegel else "rauschen")[C.NOISE_KEY[problem]]["zeilen"][modell]
    return sorted(((float(Fraction(z["F"])), z["ok_sauber"], z[f"t{sigma}"], z[f"se{sigma}"]) for z in d), key=lambda t: t[0])
