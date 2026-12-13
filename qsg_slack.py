"""Schlupfbits beim Rucksack: Zahl der Grundzustände je Kodierung (Schlupf-Vielfachheit).

Die Nebenbedingung w·x <= C wird mit Schlupfbits y zur Gleichung w·x + c·y = C; die Strafe ist (w·x + c·y - C)^2. Der Schlupf ändert A* nicht
(die Strafe ist über y schon minimiert, `qsg_probleme`), wohl aber die Zahl der Grundzustände: jede optimale Auswahl x hat so viele Grundzustände,
wie es Belegungen y mit c·y = C - w·x gibt (Satz, gilt für A > A*; die Tests zählen ihn an der vollen (x, y)-Aufzählung nach).
Hier heißt das "Schlupf-Vielfachheit" = Grundzustände ÷ optimale Auswahlen (nicht "Entartung": das Wort gehört der Matrix-Demo der Reihe).
"""

from __future__ import annotations

import numpy as np

import qsg_probleme as P
from qsg_rng import SplitMix64, mix_seed

KODIERUNGEN = ("binär", "begrenzt", "unär")


def belegungen_mit_summe(koeff: list[int], r: int) -> int:
    """Zahl der 0/1-Belegungen y mit Summe c·y = r (Zählung per DP)."""
    t = [0] * (r + 1)
    t[0] = 1
    for c in koeff:
        for s in range(r, c - 1, -1):
            t[s] += t[s - c]
    return t[r]


def auswahlen_nach_gewicht_und_wert(w, v) -> np.ndarray:
    """cnt[W][V] = Zahl der Auswahlen mit Gesamtgewicht W und Gesamtwert V (Zählung per DP, int64)."""
    W, V = sum(w), sum(v)
    cnt = np.zeros((W + 1, V + 1), dtype=np.int64)
    cnt[0, 0] = 1
    for wi, vi in zip(w, v):
        neu = cnt.copy()
        neu[wi:, vi:] += cnt[: W + 1 - wi, : V + 1 - vi]
        cnt = neu
    return cnt


def vielfachheit(p: P.Problem, kodierung: str, cnt=None) -> dict:
    """Zahl optimaler Auswahlen n_opt und Zahl g der Grundzustände (bei A > A*) für einen Rucksack mit der gewählten Schlupfkodierung."""
    cnt = auswahlen_nach_gewicht_und_wert(p.w, p.v) if cnt is None else cnt
    zul = cnt[: p.C + 1]
    opt = max(V for V in range(zul.shape[1]) if zul[:, V].any())
    koeff = P.schlupf_koeffizienten(p.C, kodierung)
    g = sum(int(zul[W, opt]) * belegungen_mit_summe(koeff, p.C - W) for W in range(p.C + 1) if zul[W, opt])
    return {"opt_wert": opt, "n_opt": int(zul[:, opt].sum()), "g": g, "bits": len(koeff)}


def vielfachheit_alle(p: P.Problem) -> dict:
    cnt = auswahlen_nach_gewicht_und_wert(p.w, p.v)
    return {k: vielfachheit(p, k, cnt) for k in KODIERUNGEN}


def kopplungen(p: P.Problem, kodierung: str | None) -> int:
    """Zahl der Paare mit Koeffizient ungleich 0 in der QUBO-Matrix (Gegenstände und, falls gegeben, Schlupfbits)."""
    a = list(p.w) + (P.schlupf_koeffizienten(p.C, kodierung) if kodierung else [])
    return sum(1 for i in range(len(a)) for j in range(i + 1, len(a)) if a[i] * a[j] != 0)


def make_klein(anteil: float, seed: int, wmax: int = 4, einheit: int = 1) -> P.Problem:
    """Kleiner Zufalls-Rucksack für das Schlupf-Experiment und die Einheiten-Messung: n = 8, Gewichte 1..wmax (mal `einheit`), Werte 1..10,
    C = einheit * int(Anteil * Summe(w)), vor dem Skalieren höchstens 14 bei wmax <= 4 (damit die volle Aufzählung mit unärem Schlupf im Test möglich bleibt)."""
    rng = SplitMix64(mix_seed(4, 8, int(round(anteil * 100)), seed, wmax))
    w1 = [1 + rng.below(wmax) for _ in range(8)]
    v = tuple(1 + rng.below(10) for _ in range(8))
    C1 = int(anteil * sum(w1))
    if wmax <= 4:
        C1 = min(C1, 14)
    return P.Problem("knap", 8, w=tuple(einheit * x for x in w1), v=v, C=einheit * max(1, C1))
