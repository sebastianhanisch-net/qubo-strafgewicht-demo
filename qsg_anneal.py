"""Annealing und Tabu-Suche (Besitzer: Stück 3 der Linie „Ising und QUBO“; Stück 2, 4 und 5 kopieren diese Datei bis auf das Präfix).

Modell (Ising model): F(s) = const + g·s + ½ sᵀAs mit s in {−1, +1}, A symmetrisch mit Nulldiagonale, minimiert.
Zähleinheit der Heuristiken ist die Δ-Bewertung: ein Vorschlag beim Simulated Annealing (SA) ist eine Δ-Bewertung, eine Tabu-Iteration sind n Δ-Bewertungen.
Der Zufall kommt nur aus `qsg_rng.SplitMix64` (plattformfest); alle Läufe eines Stapels sind unabhängige Folgen (`RngBank`), Folge r ist gleich SplitMix64(seeds[r]).

Wichtig für Leser: `numpy.log` und `numpy.exp` stammen aus der Laufzeitbibliothek; in der letzten Binärstelle können Plattformen abweichen. Läufe sind auf einer
Plattform bitgleich wiederholbar, über Plattformen hinweg nur im Band (siehe tests/test_claims.py).
"""

from __future__ import annotations

import math
import time

import numpy as np

from qsg_rng import SplitMix64

MASK = (1 << 64) - 1
GAMMA = np.uint64(0x9E3779B97F4A7C15)
M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)
S30, S27, S31, S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
TWO53 = float(1 << 53)
BASE = 3003  # Seed-Basis dieser Demo (Plan 3)

# Einheitliche Raster dieser Linie (Stück 3 und Stück 5): 36 SA-Paare (T0-Faktor, Tend-Faktor), Temperatur = Faktor mal Skala u.
SA_T0F = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SA_TEF = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
SA_GRID = [(a, b) for a in SA_T0F for b in SA_TEF if b <= a]
TABU_F = [0.03, 0.1, 0.2, 0.3, 0.5]
C_LIST = [100, 300, 1000, 3000]
STANDARD_SA = (1.0, 0.1)  # Festlegung dieser Demo, nicht aus der Literatur: T0 = 1,0 u, Tend = 0,1 u
STANDARD_TABU = 0.2  # Tabu-Dauer = 0,2 n


class RngBank:
    """R unabhängige SplitMix64-Folgen (eine je Replika); Folge r ist gleich SplitMix64(seeds[r])."""

    def __init__(self, seeds):
        self.state = np.array([int(s) & MASK for s in seeds], dtype=np.uint64)

    def draw(self, m: int) -> np.ndarray:
        """m weitere 64-Bit-Zahlen je Folge, Form (R, m)."""
        k = np.arange(1, m + 1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = self.state[:, None] + GAMMA * k[None, :]
            self.state = self.state + GAMMA * np.uint64(m)
            z = (z ^ (z >> S30)) * M1
            z = (z ^ (z >> S27)) * M2
            z = z ^ (z >> S31)
        return z


def seed_of(*parts: int) -> int:
    """Zufalls-Seed aus einer Liste ganzer Zahlen (Basis 3003), über SplitMix64 gemischt; nie `hash()`."""
    s = BASE
    for p in parts:
        s = SplitMix64((s * 1000003 + int(p)) & MASK).next_u64()
    return s


def skala_u(A, g) -> float:
    """Temperaturskala u: mittlere Betragssumme einer Zeile von A plus |g| (bei Max-Cut ohne Feld der mittlere Grad)."""
    A = np.asarray(A, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    return float(np.mean(np.abs(A).sum(axis=1) + np.abs(g)))


def _init_states(bank: RngBank, n: int) -> np.ndarray:
    u = bank.draw(n)
    return 1.0 - 2.0 * ((u >> np.uint64(63)) & np.uint64(1)).astype(np.float64)


def delta_flip(A, g, s, i) -> float:
    """Δ-Bewertung: Änderung von F beim Umlegen von Spin i, ΔF = −2 sᵢ (gᵢ + Σⱼ Aᵢⱼ sⱼ) (Einheit der Demo; bei Max-Cut ist ein Schnitt weniger ΔF = +2)."""
    return float(-2.0 * s[i] * (g[i] + A[i] @ s))


def sa_batch(A, g, const, inst_idx, seeds, B, T0, Tend, chunk=1024):
    """Simulated Annealing: Metropolis-Regel, zufälliger Platz, geometrischer Temperaturplan je Vorschlag, B Vorschläge je Lauf (B Δ-Bewertungen).

    A (K, n, n), g (K, n), const (K,): K gestapelte Instanzen; Lauf r nutzt Instanz inst_idx[r], Zufalls-Seed seeds[r], Temperaturen T0[r] bis Tend[r].
    Rückgabe: {"best": bester Wert des Laufs (R,), "final": Endwert (R,)}."""
    A = np.asarray(A, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    inst_idx = np.asarray(inst_idx, dtype=np.int64)
    R, n = len(inst_idx), A.shape[1]
    bank = RngBank(seeds)
    S = _init_states(bank, n)
    Ai = A[inst_idx]
    gi = g[inst_idx]
    Phi = gi + np.einsum("rij,rj->ri", Ai, S)
    E = np.asarray(const, dtype=np.float64)[inst_idx] + np.einsum("ri,ri->r", gi, S) + 0.5 * np.einsum("ri,ri->r", Phi - gi, S)
    best = E.copy()
    rr = np.arange(R)
    T0 = np.broadcast_to(np.asarray(T0, dtype=np.float64), (R,)).copy()
    Tend = np.broadcast_to(np.asarray(Tend, dtype=np.float64), (R,)).copy()
    lratio = np.log(Tend / T0)
    t = 0
    nn = np.uint64(n)
    while t < B:
        K = min(chunk, B - t)
        z = bank.draw(2 * K)
        sites = (z[:, :K] % nn).astype(np.int64).T.copy()
        u = (z[:, K:] >> S11).astype(np.float64) / TWO53
        thr = (-np.log1p(-u)).T.copy()
        frac = (np.arange(t, t + K, dtype=np.float64) / max(B - 1, 1))[:, None]
        temps = T0[None, :] * np.exp(lratio[None, :] * frac)
        tt = temps * thr
        for k in range(K):
            i = sites[k]
            si = S[rr, i]
            dF = -2.0 * si * Phi[rr, i]
            a = np.flatnonzero(dF <= tt[k])
            if a.size:
                ia = i[a]
                sa = si[a]
                S[a, ia] = -sa
                Phi[a] += (-2.0 * sa)[:, None] * Ai[a, ia]
                E[a] += dF[a]
                imp = E[a] < best[a] - 1e-9
                if imp.any():
                    best[a[imp]] = E[a[imp]]
        t += K
    return {"best": best, "final": E, "S": S}


def tabu_batch(A, g, const, inst_idx, seeds, n_iter, tenure, jitter=3, chunk=64):
    """1-Flip-Tabu-Suche (Tabu search): je Iteration der beste erlaubte Flip (n Δ-Bewertungen), Gleichstände durch Zufallsrauschen < 1 gebrochen,
    Tabu-Dauer = tenure + Zufallszahl 0 bis jitter, Aspiration (ein Tabu-Flip ist erlaubt, wenn er einen neuen Bestwert gibt)."""
    A = np.asarray(A, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    inst_idx = np.asarray(inst_idx, dtype=np.int64)
    R, n = len(inst_idx), A.shape[1]
    bank = RngBank(seeds)
    S = _init_states(bank, n)
    Ai = A[inst_idx]
    gi = g[inst_idx]
    Phi = gi + np.einsum("rij,rj->ri", Ai, S)
    E = np.asarray(const, dtype=np.float64)[inst_idx] + np.einsum("ri,ri->r", gi, S) + 0.5 * np.einsum("ri,ri->r", Phi - gi, S)
    best = E.copy()
    until = np.zeros((R, n), dtype=np.int64)
    ten = np.broadcast_to(np.asarray(tenure, dtype=np.int64), (R,)).copy()
    rr = np.arange(R)
    it = 0
    jm = np.uint64(jitter + 1)
    while it < n_iter:
        K = min(chunk, n_iter - it)
        z = bank.draw(K * (n + 1)).reshape(R, K, n + 1)
        noise = ((z[:, :, :n] >> S11).astype(np.float64) / TWO53) * 0.9
        jit = (z[:, :, n] % jm).astype(np.int64)
        for k in range(K):
            dF = -2.0 * S * Phi
            allowed = (until <= it + k) | (E[:, None] + dF < best[:, None] - 1e-9)
            cand = np.where(allowed, dF + noise[:, k, :], np.inf)
            i = np.argmin(cand, axis=1)
            none = ~np.isfinite(cand[rr, i])
            if none.any():
                i[none] = np.argmin((dF + noise[:, k, :])[none], axis=1)
            si = S[rr, i]
            d = dF[rr, i]
            S[rr, i] = -si
            Phi += (-2.0 * si)[:, None] * Ai[rr, i]
            E += d
            until[rr, i] = it + k + 1 + ten + jit[:, k]
            imp = E < best - 1e-9
            if imp.any():
                best[imp] = E[imp]
        it += K
    return {"best": best, "final": E, "S": S}


def stack(insts):
    """Gleich große Instanzen (mit .n, .A, .g, .const) zu Feldern stapeln."""
    n = insts[0].n
    assert all(i.n == n for i in insts)
    return np.stack([i.A for i in insts]), np.stack([i.g for i in insts]), np.array([i.const for i in insts], dtype=np.float64)


def tts99(p: float, B: float) -> float:
    """Δ-Bewertungen für 99 % Erfolg mit Neustarts: B ln(0,01) / ln(1 − p); p ≥ 0,99: B; p = 0: unendlich. Stetige Näherung (keine ganze Zahl Neustarts)."""
    if p >= 0.99:
        return float(B)
    if p <= 0:
        return math.inf
    return float(B) * math.log(0.01) / math.log(1 - p)


def tabu_tenure(n: int, faktor: float) -> int:
    """Tabu-Dauer in Iterationen: Faktor mal n, mindestens 1, höchstens n − 2."""
    return max(1, min(max(n - 2, 1), int(round(faktor * n))))


def run_sa(insts, c, params, runs, tag):
    """Je Instanz `runs` SA-Läufe mit Budget B = c·n. params = (T0f, Tendf): Temperaturen = Faktor mal Skala u der Instanz. Rückgabe (best (K, runs), Wandzeit)."""
    n = insts[0].n
    K = len(insts)
    A, g, const = stack(insts)
    idx = np.repeat(np.arange(K), runs)
    R = len(idx)
    sc = np.array([skala_u(i.A, i.g) for i in insts])[idx]
    seeds = [seed_of(tag, 11, int(idx[r]), r % runs, c) for r in range(R)]
    t0 = time.perf_counter()
    res = sa_batch(A, g, const, idx, seeds, int(c * n), params[0] * sc, params[1] * sc)
    return res["best"].reshape(K, runs), time.perf_counter() - t0


def run_sa_grid(insts, c, grid, runs, tag):
    """Wie run_sa für alle Paare eines Rasters auf einmal. Rückgabe (best (G, K, runs), Wandzeit)."""
    n = insts[0].n
    K = len(insts)
    G = len(grid)
    A, g, const = stack(insts)
    idx1 = np.repeat(np.arange(K), runs)
    idx = np.tile(idx1, G)
    cfg = np.repeat(np.arange(G), K * runs)
    R = len(idx)
    sc = np.array([skala_u(i.A, i.g) for i in insts])[idx]
    T0 = np.array([grid[q][0] for q in cfg]) * sc
    Te = np.array([grid[q][1] for q in cfg]) * sc
    seeds = [seed_of(tag, 11, int(cfg[r]), int(idx[r]), r % runs, c) for r in range(R)]
    t0 = time.perf_counter()
    res = sa_batch(A, g, const, idx, seeds, int(c * n), T0, Te)
    return res["best"].reshape(G, K, runs), time.perf_counter() - t0


def run_tabu(insts, c, tenf, runs, tag):
    """Je Instanz `runs` Tabu-Läufe mit c Iterationen (= c·n Δ-Bewertungen), Tabu-Dauer = tenf·n. Rückgabe (best (K, runs), Wandzeit)."""
    n = insts[0].n
    K = len(insts)
    A, g, const = stack(insts)
    idx = np.repeat(np.arange(K), runs)
    R = len(idx)
    ten = tabu_tenure(n, tenf)
    seeds = [seed_of(tag, 22, int(idx[r]), r % runs, c) for r in range(R)]
    t0 = time.perf_counter()
    res = tabu_batch(A, g, const, idx, seeds, int(c), ten)
    return res["best"].reshape(K, runs), time.perf_counter() - t0


def success(best, fref, tol=1e-6):
    """Erfolg = Anteil der Läufe je Instanz, die den Bezugswert erreichen (best (K, runs), fref (K,)). Rückgabe (K,)."""
    return np.mean(np.asarray(best) <= np.asarray(fref)[:, None] + tol, axis=1)
