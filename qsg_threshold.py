"""Die exakte Untergrenze A* des Strafgewichts (Aufzählung und Rucksack-DP, exakte Brüche).

Definition. opt = kleinstes f unter pen = 0. A*roh = max über alle Zustände mit pen > 0 von (opt - f) / pen. A* = max(0, A*roh) (nur zur Anzeige).
Satz (folgt aus der Definition; die Tests zählen ihn je Instanz an der Aufzählung nach): Für A >= 0 sind alle Grundzustände von f + A*pen zulässig und
optimal genau dann, wenn A > A*roh. Bei A*roh > 0 gibt es bei A = A*roh einen Gleichstand mit einem unzulässigen Grundzustand, darunter gewinnt
Unzulässiges. Es gibt keinen unzulässigen Zustand: jedes A genügt (A*roh = None).
Für jede Strafstufe k = pen genügt das kleinste f der Stufe: `stufen` liefert genau diese Tabelle.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

import qsg_probleme as P


def stufen_aufzaehlung(p: P.Problem) -> tuple[int, dict[int, int]]:
    """(opt, {pen: kleinstes f aller Zustände mit dieser Strafstufe pen > 0}) durch Aufzählung aller 2^n Zustände (n <= 22)."""
    U = P._matrizen(p) if p.kind != "knap" else None
    lo_f: dict[int, int] = {}
    opt = None
    for lo in range(0, 1 << p.n, P.BLOCK):
        f, pen = P.block_f_pen(p, lo, min(lo + P.BLOCK, 1 << p.n), U)
        for k in np.unique(pen):
            m = int(f[pen == k].min())
            k = int(k)
            if k == 0:
                opt = m if opt is None else min(opt, m)
            else:
                lo_f[k] = min(lo_f.get(k, m), m)
    return opt, lo_f


def rucksack_dp(w, v, C: int) -> list[int | None]:
    """best[W] = größter Wert bei genau dem Gesamtgewicht W (None, wenn W nicht erreichbar), W = 0..Summe(w); pseudopolynomielle DP."""
    total = sum(w)
    neg = -(10**9)
    best = np.full(total + 1, neg, dtype=np.int64)
    best[0] = 0
    for wi, vi in zip(w, v):
        neu = best.copy()
        neu[wi:] = np.maximum(best[wi:], best[: total + 1 - wi] + vi)
        best = neu
    return [None if int(b) <= neg // 2 else int(b) for b in best]


def stufen_dp(p: P.Problem) -> tuple[int, dict[int, int]]:
    """Wie `stufen_aufzaehlung`, für den Rucksack per DP über das genaue Gesamtgewicht (beliebiges n; Strafstufe (W - C)^2 je Gesamtgewicht W > C)."""
    best = rucksack_dp(p.w, p.v, p.C)
    opt = -max(b for b in best[: p.C + 1] if b is not None)
    return opt, {(W - p.C) ** 2: -best[W] for W in range(p.C + 1, len(best)) if best[W] is not None}


def stufen(p: P.Problem) -> tuple[int, dict[int, int]]:
    return stufen_dp(p) if p.kind == "knap" else stufen_aufzaehlung(p)


def astar_roh(opt: int, lo_f: dict[int, int]) -> Fraction | None:
    """A*roh aus der Stufentabelle; None, wenn es keinen unzulässigen Zustand gibt."""
    if not lo_f:
        return None
    return max(Fraction(opt - f, k) for k, f in lo_f.items())


def astar_anzeige(a_roh: Fraction | None) -> Fraction:
    """A* = max(0, A*roh); ohne unzulässigen Zustand 0."""
    return Fraction(0) if a_roh is None else max(Fraction(0), a_roh)


def analyse(p: P.Problem) -> dict:
    """opt, A*roh, A*, die bestimmende Strafstufe und die Stufentabelle einer Instanz."""
    opt, lo_f = stufen(p)
    a_roh = astar_roh(opt, lo_f)
    bestimmend = [k for k, f in lo_f.items() if a_roh is not None and Fraction(opt - f, k) == a_roh]
    return {"opt": opt, "stufen": lo_f, "a_roh": a_roh, "a_stern": astar_anzeige(a_roh), "bestimmend": sorted(bestimmend)}


def gut_bei(opt: int, lo_f: dict[int, int], A) -> bool:
    """Sind bei A alle Grundzustände zulässig und optimal? Entscheidet nur aus der Stufentabelle: für jede Strafstufe k gilt opt < f_min(k) + A*k."""
    A = Fraction(A)
    return all(opt < f + A * k for k, f in lo_f.items())


def halbierung_ueber_a(gut, hi=Fraction(64), schritte: int = 60):
    """Zweiter Weg zu A* (nur Tests): kleinstes A mit gut(A) per Bisektion über A; `gut` ist eine beliebige Entscheidung (z. B. aus der
    vollen Aufzählung der Grundzustände). Rückgabe (lo, hi): A* liegt in [lo, hi]; (0, 0), wenn schon A = 0 genügt."""
    lo = Fraction(0)
    if gut(lo):
        return lo, lo
    while not gut(hi):
        hi *= 2
    for _ in range(schritte):
        mid = (lo + hi) / 2
        if gut(mid):
            hi = mid
        else:
            lo = mid
    return lo, hi
