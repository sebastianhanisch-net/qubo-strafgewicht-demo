"""Strafgewicht A unter Rauschen auf den programmierten Koeffizienten (Reiter; σ ist eine ANNAHME, keine Hardwaremessung).

Modell: Auf jeden programmierten Koeffizienten wird eine Normalzahl mit Standardabweichung σ · c_max addiert; c_max ist der größte Betrag
unter den programmierten Koeffizienten. Zwei Arten, zu programmieren:
* "QUBO": Diagonale (linear) und alle Nebendiagonalen ungleich 0 der QUBO-Matrix.
* "Ising": h aller Qubits und J aller Kopplungen ungleich 0 (nach x = (1 + s)/2).
Treffer = der Grundzustand der verrauschten Aufgabe (mit stetigem Rauschen eindeutig) ist zulässig und optimal. F = A ÷ S (Skala S = größter Koeffizient
der Zielfunktion). Ein Rasterpunkt von F ist ein Punkt des Faktor-2-Gitters, kein gemessenes Fenster.
Aufzählung aller 2^n Zustände (n = 14 in der Messung); Rauschen je (Instanz, Modell, Ziehung) einmal gezogen und für alle F und σ wiederverwendet
(gemeinsame Zufallszahlen: Unterschiede zwischen F-Werten sind nicht Ziehungsrauschen).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

import qsg_probleme as P
from qsg_rng import SplitMix64, mix_seed

MODELLE = ("QUBO", "Ising")
SIGMAS = (0.01, 0.03)
F_GITTER = tuple(Fraction(2) ** k for k in range(-4, 6))  # 1/16 .. 32


def qubo_zu_ising(lin, quad, c0):
    """x = (1 + s)/2: h_i = lin_i/2 + (Summe der Paarkoeffizienten von i)/4, J_ij = quad_ij/4, Konstante = Summe lin/2 + Summe quad/4 + c0."""
    n = len(lin)
    h = [Fraction(c) / 2 for c in lin]
    J = {}
    c = Fraction(c0) + sum((Fraction(x) / 2 for x in lin), Fraction(0))
    for (i, j), q in quad.items():
        if q != 0:
            J[(i, j)] = Fraction(q) / 4
            h[i] += Fraction(q) / 4
            h[j] += Fraction(q) / 4
            c += Fraction(q) / 4
    return h, J, c


def paare(n: int):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def koeffizientenvektor(p: P.Problem, A, modell: str):
    """(Koeffizienten c als float-Vektor [n lineare, dann alle Paare i<j], Maske der programmierten Einträge, c_max). Paare ohne Eintrag sind 0 und nicht programmiert."""
    lin, quad, c0 = P.qubo(p, A)
    n = p.n
    if modell == "Ising":
        h, J, _ = qubo_zu_ising(lin, quad, c0)
        vec = [float(x) for x in h] + [float(J.get(pr, 0)) for pr in paare(n)]
        maske = [True] * n + [J.get(pr, 0) != 0 for pr in paare(n)]
    else:
        vec = [float(x) for x in lin] + [float(quad.get(pr, 0)) for pr in paare(n)]
        maske = [True] * n + [quad.get(pr, 0) != 0 for pr in paare(n)]
    c = np.array(vec)
    m = np.array(maske)
    return c, m, float(np.abs(c[m]).max())


def monome(n: int, modell: str) -> np.ndarray:
    """(2^n, n + n(n-1)/2): je Zustand die Monome [x_i] und [x_i x_j] (QUBO) bzw. [s_i] und [s_i s_j] mit s = 2x - 1 (Ising)."""
    X = P.bits(n, 0, 1 << n, np.float64)
    V = X if modell == "QUBO" else 2 * X - 1
    cols = [V] + [(V[:, i] * V[:, j])[:, None] for i, j in paare(n)]
    return np.concatenate(cols, axis=1)


def energien(p: P.Problem, A: Fraction) -> np.ndarray:
    """f + A * pen für alle 2^n Zustände (float64; bei kleinem n und ganzzahligem Zähler/Nenner exakt genug für die Auswahl des Grundzustands)."""
    f, pen = P.alle_f_pen(p)
    return f.astype(np.float64) + float(A) * pen.astype(np.float64)


def gut_maske(p: P.Problem) -> np.ndarray:
    f, pen = P.alle_f_pen(p)
    opt = f[pen == 0].min()
    return (pen == 0) & (f == opt)


def grundzustand_mit_rauschen(p: P.Problem, A, modell: str, rausch: np.ndarray, M: np.ndarray | None = None) -> int:
    """Index des Grundzustands von f + A*pen + Monome · rausch (rausch: Vektor in der Reihenfolge von `koeffizientenvektor`)."""
    M = monome(p.n, modell) if M is None else M
    return int(np.argmin(energien(p, Fraction(A)) + M @ rausch))


def normalzahlen(seed: int, k: int) -> np.ndarray:
    rng = SplitMix64(seed)
    return np.array([rng.normal() for _ in range(k)])


def messe_instanz(p: P.Problem, F_gitter, sigmas, seed: int, ziehungen: int = 10, norm: str = "cmax") -> dict:
    """Je Modell und F: ok_sauber (rauschfrei, alle Grundzustände gut) und der Trefferanteil je σ über `ziehungen` Ziehungen.
    Rückgabe {modell: {F: {"sauber": bool, sigma: Trefferanteil}}}.
    `norm` legt fest, worauf σ sich bezieht: "cmax" (Standard der Demo: größter programmierter Betrag, wächst mit A) oder "S" (fester Pegel σ·S, Skala der Zielfunktion, unabhängig von A)."""
    if norm not in ("cmax", "S"):
        raise ValueError(norm)
    n = p.n
    gut = gut_maske(p)
    S = Fraction(p.skala())
    k = n + n * (n - 1) // 2
    out = {}
    for modell in MODELLE:
        M = monome(n, modell)
        z = np.stack([normalzahlen(mix_seed(seed, 1 if modell == "QUBO" else 2, d), k) for d in range(ziehungen)], axis=1)  # (k, ziehungen)
        out[modell] = {}
        for F in F_gitter:
            A = F * S
            E = energien(p, A)
            sauber = bool(np.all(gut[E == E.min()]))
            c, maske, cmax = koeffizientenvektor(p, A, modell)
            eintrag = {"sauber": sauber}
            for sg in sigmas:
                rausch = (sg * (cmax if norm == "cmax" else float(S))) * z * maske[:, None]
                En = E[:, None] + M @ rausch
                eintrag[sg] = float(np.mean(gut[np.argmin(En, axis=0)]))
            out[modell][F] = eintrag
    return out


def instanz_noise(kind: str, k: int, n: int = 14) -> P.Problem:
    """Instanz k der Rausch-Messung: gewichtete unabhängige Menge G(n; 0,25) oder Bisektion G(n; 0,3) (mittlerer Grad p·(n-1))."""
    if kind == "mis":
        return P.make_problem("mis", n, 0.25 * (n - 1), 100000 + k, True)
    return P.make_problem("bis", n, 0.3 * (n - 1), 100000 + k)


def aggregiere(rows: list[dict], sigmas=SIGMAS) -> dict:
    """Mittel und Standardfehler über Instanzen: {modell: {F: (ok_sauber, {sigma: (mittel, se)})}}."""
    out = {}
    for modell in MODELLE:
        out[modell] = {}
        for F in rows[0][modell]:
            sauber = float(np.mean([r[modell][F]["sauber"] for r in rows]))
            t = {}
            for sg in sigmas:
                a = np.array([r[modell][F][sg] for r in rows])
                t[sg] = (float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))))
            out[modell][F] = (sauber, t)
    return out
