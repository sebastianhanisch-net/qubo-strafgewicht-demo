"""Probleme mit Nebenbedingung als (f, pen)-Tabellen: Erzeuger, Handbeispiele, Aufzählung, QUBO-Koeffizienten.

Alle Aufgaben werden minimiert: E(x) = f(x) + A * pen(x), pen(x) = 0 genau für zulässige x (Strafgewicht A).
* "mis"  unabhängige Menge: f = -(Gewicht der gewählten Knoten), pen = Zahl der Kanten mit zwei gewählten Enden.
* "bis"  Bisektion (Graph in zwei gleich große Hälften teilen): f = Zahl der Kanten zwischen den Hälften, pen = (Zahl gewählter Knoten - n/2)^2.
* "knap" Rucksack: f = -(Wert), pen = (Überschuss)^2 in Gewichtseinheiten, mit der Strafe schon über den Schlupf minimiert
  (pen = (W - C)^2 für W > C, sonst 0; der Schlupf ändert A* nicht, siehe qsg_slack).

Jede Einheit ist eine kleine Funktion mit eigenem Test (tests/test_probleme.py, Orakel in tests/test_oracle_*.py). Zufall nur über SplitMix64
(qsg_rng). Die Aufzählung läuft in Blöcken (kleiner Speicherbedarf, n <= 20).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from qsg_rng import SplitMix64, mix_seed

BLOCK = 1 << 16
KIND_CODE = {"mis": 1, "bis": 2, "knap": 3}


@dataclass(frozen=True)
class Problem:
    """Eine Instanz. mis: w Gewichte, edges Kanten. bis: edges. knap: w Gewichte, v Werte, C Budget."""

    kind: str
    n: int
    edges: tuple = ()
    w: tuple = ()
    v: tuple = ()
    C: int = 0

    def grade(self) -> tuple:
        d = [0] * self.n
        for i, j in self.edges:
            d[i] += 1
            d[j] += 1
        return tuple(d)

    def skala(self) -> int:
        """S = größter Koeffizient der Zielfunktion f in QUBO-Form (mis: w_max; bis: max(Grad_max, 2); knap: v_max)."""
        if self.kind == "mis":
            return max(self.w)
        if self.kind == "bis":
            return max(max(self.grade()), 2)
        return max(self.v)

    def spanne(self) -> int:
        """Summe der Beträge aller Koeffizienten von f in QUBO-Form (mis: Summe der Gewichte; bis: Summe der Grade + 2 je Kante; knap: Summe der Werte)."""
        if self.kind == "mis":
            return sum(self.w)
        if self.kind == "bis":
            return sum(self.grade()) + 2 * len(self.edges)
        return sum(self.v)

    def a_th(self):
        """Hinreichende Schranke für A (per Aufzählung geprüft): mis größtes Minimum der Kantenendgewichte, bis größter Grad; knap: keine."""
        if self.kind == "mis":
            return max(min(self.w[i], self.w[j]) for i, j in self.edges) if self.edges else 0
        if self.kind == "bis":
            return max(self.grade())
        return None


def f_pen(p: Problem, x) -> tuple[int, int]:
    """(f, pen) eines Zustands x aus der Definition (reine Python-Schleifen, kein Feldzugriff)."""
    n = p.n
    if p.kind == "mis":
        return -sum(p.w[i] * x[i] for i in range(n)), sum(1 for i, j in p.edges if x[i] and x[j])
    if p.kind == "bis":
        return sum(1 for i, j in p.edges if x[i] != x[j]), (sum(x) - n // 2) ** 2
    W = sum(p.w[i] * x[i] for i in range(n))
    return -sum(p.v[i] * x[i] for i in range(n)), (W - p.C) ** 2 if W > p.C else 0


def bits(n: int, lo: int, hi: int, dtype=np.float32) -> np.ndarray:
    """Zustände lo..hi-1 als 0/1-Matrix (Zeile z: Bit i von z ist x_i)."""
    z = np.arange(lo, hi, dtype=np.int64)
    return ((z[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1).astype(dtype)


def _matrizen(p: Problem):
    n = p.n
    U = np.zeros((n, n), dtype=np.float32)
    for i, j in p.edges:
        U[i, j] = 1.0
    return U


def block_f_pen(p: Problem, lo: int, hi: int, U=None) -> tuple[np.ndarray, np.ndarray]:
    """(f, pen) als Ganzzahlfelder für die Zustände lo..hi-1 (nur n <= 22)."""
    X = bits(p.n, lo, hi)
    if p.kind == "knap":
        W = X @ np.array(p.w, dtype=np.float32)
        f = -(X @ np.array(p.v, dtype=np.float32))
        Wi = np.rint(W).astype(np.int64)
        pen = np.where(Wi > p.C, (Wi - p.C) ** 2, 0)
        return np.rint(f).astype(np.int64), pen.astype(np.int64)
    if U is None:
        U = _matrizen(p)
    inner = ((X @ U) * X).sum(axis=1, dtype=np.float64)
    if p.kind == "mis":
        f = -(X @ np.array(p.w, dtype=np.float32)).astype(np.float64)
        pen = inner
    else:
        deg = np.array(p.grade(), dtype=np.float32)
        f = (X @ deg).astype(np.float64) - 2.0 * inner
        pen = (X.sum(axis=1, dtype=np.float64) - p.n // 2) ** 2
    return np.rint(f).astype(np.int64), np.rint(pen).astype(np.int64)


def alle_f_pen(p: Problem) -> tuple[np.ndarray, np.ndarray]:
    """Alle 2^n Zustände (nur für Tests und kleine n)."""
    U = _matrizen(p) if p.kind != "knap" else None
    teile = [block_f_pen(p, lo, min(lo + BLOCK, 1 << p.n), U) for lo in range(0, 1 << p.n, BLOCK)]
    return np.concatenate([t[0] for t in teile]), np.concatenate([t[1] for t in teile])


# --------------------------------------------------------------------------------------------- Grundzustände aus der Definition
def grundzustaende(p: Problem, A) -> dict:
    """Grundzustandsmenge von E = f + A*pen durch Aufzählung (ganzzahlig: Zähler und Nenner von A), n <= 20.

    Rückgabe: e0 (kleinste Energie), e1 (nächstgrößere Energie oder None), anzahl (Grundzustände), unzulaessig (davon mit pen > 0),
    nicht_optimal (davon zulässig, aber f > opt), opt (kleinstes f bei pen = 0)."""
    A = Fraction(A)
    num, den = A.numerator, A.denominator
    U = _matrizen(p) if p.kind != "knap" else None
    teile = [block_f_pen(p, lo, min(lo + BLOCK, 1 << p.n), U) for lo in range(0, 1 << p.n, BLOCK)]
    opt = min(int(f[pen == 0].min()) for f, pen in teile if (pen == 0).any())
    kleinste = sorted({int(t) for f, pen in teile for t in np.unique(den * f + num * pen)[:2]})
    best = kleinste[0]
    zweite = kleinste[1] if len(kleinste) > 1 else None
    anzahl = unz = nopt = 0
    for f, pen in teile:
        g = den * f + num * pen == best
        anzahl += int(g.sum())
        unz += int((g & (pen > 0)).sum())
        nopt += int((g & (pen == 0) & (f > opt)).sum())
    return {"e0": Fraction(best, den), "e1": None if zweite is None else Fraction(zweite, den), "anzahl": anzahl, "unzulaessig": unz,
            "nicht_optimal": nopt, "opt": opt}


# --------------------------------------------------------------------------------------------- QUBO-Koeffizienten
def schlupf_koeffizienten(C: int, kodierung: str) -> list[int]:
    """Koeffizienten der Schlupfbits: binär 1,2,4,.. (Bereich bis 2^m - 1 >= C), begrenzt (Bereich genau 0..C), unär C Bits mit Koeffizient 1."""
    if C <= 0:
        return []
    if kodierung == "unär":
        return [1] * C
    if kodierung == "binär":
        return [2**k for k in range(C.bit_length())]
    if kodierung == "begrenzt":
        K = C.bit_length() - 1
        return [2**k for k in range(K)] + [C - (2**K - 1)]
    raise ValueError(kodierung)


def qubo(p: Problem, A, kodierung: str = "begrenzt"):
    """QUBO E(x) = c0 + sum lin_i x_i + sum_{i<j} quad_ij x_i x_j (obere Dreiecksform, exakte Brüche) aus der Definition von f + A*pen.

    Rückgabe (lin, quad, c0); beim Rucksack stehen die Schlupfbits hinter den Gegenständen."""
    A = Fraction(A)
    n = p.n
    if p.kind == "mis":
        lin = [Fraction(-p.w[i]) for i in range(n)]
        quad = {(i, j): A for i, j in p.edges}
        return lin, quad, Fraction(0)
    if p.kind == "bis":
        h = n // 2
        deg = p.grade()
        lin = [Fraction(deg[i]) + A * (1 - 2 * h) for i in range(n)]
        quad = {(i, j): 2 * A for i in range(n) for j in range(i + 1, n)}
        for i, j in p.edges:
            quad[(i, j)] -= 2
        return lin, quad, A * h * h
    a = list(p.w) + schlupf_koeffizienten(p.C, kodierung)
    lin = [(-Fraction(p.v[i]) if i < n else Fraction(0)) + A * (a[i] ** 2 - 2 * p.C * a[i]) for i in range(len(a))]
    quad = {(i, j): 2 * A * a[i] * a[j] for i in range(len(a)) for j in range(i + 1, len(a))}
    return lin, quad, A * p.C**2


def qubo_energie(lin, quad, c0, x) -> Fraction:
    e = Fraction(c0)
    for i, c in enumerate(lin):
        e += c * x[i]
    for (i, j), c in quad.items():
        e += c * x[i] * x[j]
    return e


def spreizung(lin, quad):
    """Größter geteilt durch kleinster Betrag der Koeffizienten ungleich 0 (QUBO-Form); None, wenn es keine gibt."""
    a = [abs(c) for c in list(lin) + list(quad.values()) if c != 0]
    return max(a) / min(a) if a else None


# --------------------------------------------------------------------------------------------- Handbeispiele (erfunden)
HAND = {
    "Pfad mit drei Knoten (Handbeispiel A)": Problem("mis", 3, edges=((0, 1), (1, 2)), w=(3, 4, 3)),
    "Zwei Dreiecke mit Brücke (Handbeispiel B)": Problem("bis", 6, edges=((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3))),
    "Rucksack mit vier Gegenständen (Handbeispiel C)": Problem("knap", 4, w=(4, 4, 3, 3), v=(8, 8, 5, 5), C=9),
    "Eine Kante, ungewichtet (Handbeispiel D)": Problem("mis", 2, edges=((0, 1),), w=(1, 1)),
    "Zwei getrennte Kanten (Handbeispiel E)": Problem("bis", 4, edges=((0, 1), (2, 3))),
}


# --------------------------------------------------------------------------------------------- Zufallsinstanzen
def gnp_kanten(rng: SplitMix64, n: int, p: float) -> list[tuple[int, int]]:
    """Zufallsgraph G(n, p): je Paar i < j erst die Ziehung `random() < p` (Reihenfolge fest, damit Zufalls-Seeds reproduzierbar sind)."""
    return [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]


def make_problem(kind: str, n: int, grad: float = 3.0, seed: int = 0, gewichtet: bool = True, einheit: int = 1) -> Problem:
    """Zufallsinstanz. Graphen G(n, p) mit mittlerem Grad `grad` (p = grad/(n-1)); Instanzen ohne Kante werden mit einem anderen
    Zusatz im Zufalls-Seed neu gezogen (deterministisch). mis: Gewichte 1..10 (gewichtet) oder 1. bis: n gerade. knap: Gewichte 1..15 mal
    `einheit`, Werte 1..20, Budget C = einheit * floor(Summe(w)/2) (alle Gewichte und das Budget mit derselben Einheit, A* teilt sich durch einheit^2)."""
    if kind == "knap":
        rng = SplitMix64(mix_seed(KIND_CODE[kind], n, 0, seed, 0))
        w1 = [1 + rng.below(15) for _ in range(n)]
        v = [1 + rng.below(20) for _ in range(n)]
        return Problem("knap", n, w=tuple(einheit * x for x in w1), v=tuple(v), C=einheit * (sum(w1) // 2))
    if kind == "bis" and n % 2:
        raise ValueError("Bisektion braucht gerades n")
    pr = grad / (n - 1)
    for salz in range(64):
        rng = SplitMix64(mix_seed(KIND_CODE[kind], n, int(round(grad * 10)), seed, salz))
        edges = gnp_kanten(rng, n, pr)
        if edges:
            break
    else:
        raise RuntimeError("keine Instanz mit Kante gefunden")
    if kind == "bis":
        return Problem("bis", n, edges=tuple(edges))
    w = tuple(1 + rng.below(10) for _ in range(n)) if gewichtet else (1,) * n
    return Problem("mis", n, edges=tuple(edges), w=w)
