"""Faustregeln für das Strafgewicht gegen die exakte Untergrenze A*.

Faustregeln (Skala S = größter Koeffizient der Zielfunktion, `Problem.skala`): A = S, A = 1,5 S, A = 2 S, A = Spanne (Summe der Beträge aller Koeffizienten
der Zielfunktion). ok(R) = Anteil der Instanzen mit R > A*roh (strikt: bei R = A* gibt es einen Gleichstand mit einem unzulässigen Grundzustand);
Überschuss = Median von R ÷ A* über die Instanzen mit A* > 0 (Zähler: Regelwert, Nenner: A*).
"""

from __future__ import annotations

import statistics
from fractions import Fraction

import qsg_probleme as P
import qsg_threshold as T

REGELN = ("A = S", "A = 1,5 S", "A = 2 S", "A = Spanne")
FAKTOREN = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(4))


def regelwerte(p: P.Problem) -> dict[str, Fraction]:
    S = Fraction(p.skala())
    return {"A = S": S, "A = 1,5 S": Fraction(3, 2) * S, "A = 2 S": 2 * S, "A = Spanne": Fraction(p.spanne())}


def ueberschuss(R, a_roh: Fraction | None) -> Fraction | None:
    """R ÷ A* (Zähler Regelwert, Nenner A*), nur für A*roh > 0."""
    return Fraction(R) / a_roh if (a_roh is not None and a_roh > 0) else None


def zeile(p: P.Problem) -> dict:
    """Eine Instanz der Faustregel-Messung: A*roh (als Bruch), Skala, Spanne, hinreichende Schranke."""
    a = T.analyse(p)
    return {"a_roh": a["a_roh"], "S": p.skala(), "spanne": p.spanne(), "a_th": p.a_th()}


def zelle(kind: str, n: int, grad: float, gewichtet: bool, seeds, einheit: int = 1) -> list[dict]:
    """Die Instanzzeilen einer Zelle (Problem, n, Grad): je Zufalls-Seed eine Zeile."""
    return [{"seed": int(s), **zeile(P.make_problem(kind, n, grad, int(s), gewichtet, einheit))} for s in seeds]


def statistik(zeilen: list[dict]) -> dict:
    """Aus den Instanzzeilen: Zahl, Anteil A* = S, ok(R) je Regel, ok(F·S) je Faktor, Median A*/S, Median-Überschuss je Regel (nur A* > 0)."""
    N = len(zeilen)
    S = [Fraction(z["S"]) for z in zeilen]
    roh = [z["a_roh"] for z in zeilen]
    out = {"n": N, "anteil_astern_gleich_s": sum(1 for a, s in zip(roh, S) if a is not None and a == s) / N,
           "anteil_astern_null": sum(1 for a in roh if a is None or a <= 0) / N}
    werte = [
        {"A = S": s, "A = 1,5 S": Fraction(3, 2) * s, "A = 2 S": 2 * s, "A = Spanne": Fraction(z["spanne"])}
        for z, s in zip(zeilen, S)
    ]
    out["ok"] = {r: sum(1 for w, a in zip(werte, roh) if a is None or w[r] > a) / N for r in REGELN}
    out["ueberschuss"] = {}
    for r in REGELN:
        u = [float(w[r] / a) for w, a in zip(werte, roh) if a is not None and a > 0]
        out["ueberschuss"][r] = statistics.median(u) if u else None
    out["ok_faktor"] = {str(f): sum(1 for z, s in zip(zeilen, S) if z["a_roh"] is None or f * s > z["a_roh"]) / N for f in FAKTOREN}
    q = [float(a / s) for a, s in zip(roh, S) if a is not None]
    out["median_astern_durch_s"] = statistics.median(q) if q else None
    out["min_astern_durch_s"] = min(q) if q else None
    out["max_astern_durch_s"] = max(q) if q else None
    return out


def pool(stat_je_zelle: list[list[dict]]) -> dict:
    """Mehrere Zellen eines Problems zusammen (alle Instanzzeilen)."""
    return statistik([z for zellen in stat_je_zelle for z in zellen])
