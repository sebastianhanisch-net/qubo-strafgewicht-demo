"""Matrixform: QUBO und Ising, Umrechnung mit Prüfer, Aufzählung aller 2^n Belegungen und die Instanzerzeuger der Linie „Ising und QUBO“.

Konvention (gilt in der ganzen Linie):
* QUBO: E(x) = c + sum_{i<=j} Q[i][j] x_i x_j, x in {0,1}^n, Q obere Dreiecksmatrix (die Diagonale sind die linearen Terme), Minimierung.
  Stehen Einträge unterhalb der Diagonale, werden Q[i][j] und Q[j][i] addiert.
* Ising: E(s) = c + sum_i h_i s_i + sum_{i<j} J[i][j] s_i s_j, s in {-1,+1}^n, Minimierung, J obere Dreiecksmatrix mit Diagonale 0.
* Abbildung: x = (1 + s) / 2, also x = 1 genau dann, wenn s = +1.
* Zustandsnummer k der Aufzählung: Bit i von k ist x_i.

Die Aufzählung rechnet in float64 und ist nur exakt, solange alle Zwischensummen ganzzahlig (oder dyadisch) unter 2^53 bleiben; die Zahlenpartition
ist darum nur bis b = 20 zugelassen (`B_MATRIX_MAX`). Zufall nur über den übergebenen Generator (`qsg_rng`). Reine Funktionen, kein Streamlit.
"""

import numpy as np

from qsg_rng import SplitMix64, mix_seed

N_AUFZAEHLUNG_MAX = 22  # 2^22 Belegungen: etwa 128 MiB Spitze, gemessen in der Vormessung; die Oberfläche geht nur bis 20
B_MATRIX_MAX = 20  # Matrixprüfer der Zahlenpartition nur für Zahlen bis 2^20 (float64 bleibt exakt)

_BITS: dict = {}


# ----------------------------------------------------------------------------------------------------------------- Aufzählung
def bits(m: int) -> np.ndarray:
    """(2^m, m)-Matrix der Bits als float64: Bit i der Zeilennummer steht in Spalte i."""
    if m not in _BITS:
        k = np.arange(1 << m, dtype=np.int64)
        _BITS[m] = ((k[:, None] >> np.arange(m)) & 1).astype(np.float64)
    return _BITS[m]


def _quadratisch_halbiert(M: np.ndarray, lin: np.ndarray, c: float, spin: bool) -> np.ndarray:
    """E(b) = c + lin.b + b^T M b für alle 2^n Belegungen (b = x oder, mit spin, b = 2x - 1), halbiert: E = E_hoch + E_tief + Kreuzterm.
    Der Kreuzterm ist ein Matrixprodukt; Index k = k_hoch * 2^n_tief + k_tief."""
    n = len(lin)
    if n > N_AUFZAEHLUNG_MAX:
        raise ValueError(f"Aufzählung nur bis n = {N_AUFZAEHLUNG_MAX} (n = {n}).")
    if n == 0:
        return np.array([float(c)])
    nl = n // 2
    nh = n - nl
    XL = bits(nl)
    XH = bits(nh)
    if spin:
        XL = 2.0 * XL - 1.0
        XH = 2.0 * XH - 1.0
    EL = ((XL @ M[:nl, :nl]) * XL).sum(axis=1) + XL @ lin[:nl]
    EH = ((XH @ M[nl:, nl:]) * XH).sum(axis=1) + XH @ lin[nl:]
    kreuz = M[:nl, nl:] + M[nl:, :nl].T
    E = EH[:, None] + EL[None, :] + (XH @ kreuz.T) @ XL.T + c
    return E.ravel()


def energien_qubo(Q, c: float = 0.0) -> np.ndarray:
    """Energie jeder der 2^n Belegungen x des QUBO."""
    Q = np.asarray(Q, dtype=np.float64)
    return _quadratisch_halbiert(Q, np.zeros(Q.shape[0]), c, spin=False)


def energien_ising(h, J, c: float = 0.0) -> np.ndarray:
    """Energie der Spin-Belegung s = 2x - 1 für jede Belegungsnummer k (gleiche Nummerierung wie `energien_qubo`)."""
    J = np.asarray(J, dtype=np.float64)
    if np.any(np.diag(J) != 0):
        raise ValueError("J braucht die Diagonale 0 (s_i * s_i = 1 wäre eine Konstante).")
    return _quadratisch_halbiert(J, np.asarray(h, dtype=np.float64), c, spin=True)


def grundzustaende(E: np.ndarray):
    """(kleinste Energie, Nummern aller Belegungen mit genau dieser Energie)."""
    emin = E.min()
    return emin, np.flatnonzero(E == emin)


def zustaende_bits(nummern: np.ndarray, n: int) -> np.ndarray:
    """Zustandsnummern -> (Zahl, n)-Matrix aus 0 und 1."""
    return ((np.asarray(nummern, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.int64)


# ----------------------------------------------------------------------------------------------------------------- Umrechnung
def qubo_zu_ising(Q, c: float = 0.0):
    """x = (1 + s) / 2 eingesetzt. J_ij = Q_ij / 4, h_i = Q_ii / 2 + (Summe der Q-Einträge von i) / 4, c' = c + sum Q_ii / 2 + sum Q_ij / 4.
    Rückgabe (h, J obere Dreiecksmatrix, c')."""
    Q = np.asarray(Q, dtype=np.float64)
    d = np.diag(Q).copy()
    U = np.triu(Q, 1) + np.tril(Q, -1).T
    J = U / 4.0
    h = d / 2.0 + (U.sum(axis=1) + U.sum(axis=0)) / 4.0
    return h, J, c + d.sum() / 2.0 + U.sum() / 4.0


def ising_zu_qubo(h, J, c: float = 0.0):
    """s = 2x - 1 eingesetzt. Q_ij = 4 J_ij, Q_ii = 2 h_i - 2 (Summe der J-Einträge von i), c' = c - sum h_i + sum J_ij. Rückgabe (Q obere Dreiecksmatrix, c')."""
    h = np.asarray(h, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    U = np.triu(J, 1) + np.tril(J, -1).T
    Q = 4.0 * U
    Q[np.diag_indices_from(Q)] = 2.0 * h - 2.0 * (U.sum(axis=1) + U.sum(axis=0))
    return Q, c - h.sum() + U.sum()


def abweichungen(E1: np.ndarray, E2: np.ndarray) -> int:
    """Zahl der Belegungen, in denen die beiden Energien nicht gleich (==) sind."""
    return int(np.count_nonzero(E1 != E2))


def pruefe_aequivalenz(Q, c: float = 0.0, ising_direkt=None) -> dict:
    """Der Prüfer: QUBO gegen den aus Q umgerechneten Ising (und, wenn gegeben, gegen einen direkt aufgestellten Ising (h, J, c)) in allen 2^n Belegungen.
    Rückgabe: {"belegungen": 2^n, "abweichend_umgerechnet": k, "abweichend_direkt": k oder None}."""
    E = energien_qubo(Q, c)
    h, J, cc = qubo_zu_ising(Q, c)
    res = {"belegungen": len(E), "abweichend_umgerechnet": abweichungen(E, energien_ising(h, J, cc)), "abweichend_direkt": None}
    if ising_direkt is not None:
        hd, Jd, cd = ising_direkt
        res["abweichend_direkt"] = abweichungen(E, energien_ising(hd, Jd, cd))
    return res


# ----------------------------------------------------------------------------------------------------------------- Instanzerzeuger
def instanz_rng(*teile: int) -> SplitMix64:
    """Zufallsquelle einer Instanz: SplitMix64 mit dem Zufalls-Seed mix_seed(Messreihe, n, Parameter, ..., Nummer)."""
    return SplitMix64(mix_seed(*teile))


def gnp_kanten(rng: SplitMix64, n: int, p: float, W: int = 1):
    """Zufallsgraph G(n, p) mit Kantengewichten 1..W als Liste (i, j, w), i < j. Ziehungsreihenfolge je Paar: erst random() < p, dann (nur W > 1) das Gewicht."""
    kanten = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                kanten.append((i, j, 1 if W == 1 else rng.randint(1, W)))
    return kanten


def zahlen_verschieden(rng: SplitMix64, n: int, b: int):
    """n paarweise verschiedene Zahlen aus 1..2^b (Ziehen mit Verwerfen); verlangt 2^b >= n."""
    if (1 << b) < n:
        raise ValueError(f"Aus 1..2^{b} lassen sich keine {n} verschiedenen Zahlen ziehen.")
    gesehen, a = set(), []
    while len(a) < n:
        v = rng.randint(1, 1 << b)
        if v not in gesehen:
            gesehen.add(v)
            a.append(v)
    return a


def b_minimum(n: int) -> int:
    """Kleinstes b, für das aus 1..2^b n verschiedene Zahlen existieren."""
    return max(1, (n - 1).bit_length())


def zufalls_qubo(rng: SplitMix64, n: int, d: float, R: int) -> np.ndarray:
    """Zufalls-QUBO: jeder Eintrag der oberen Dreiecksmatrix (mit Diagonale) ist mit Wahrscheinlichkeit d ungleich 0, mit Betrag 1..R und zufälligem Vorzeichen."""
    Q = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if rng.random() < d:
                v = rng.randint(1, R)
                Q[i, j] = v if rng.random() < 0.5 else -v
    return Q


def freie_variablen(Q) -> int:
    """Variablen ohne jeden Koeffizienten (Zeile und Spalte null): jede verdoppelt die Zahl der Grundzustände."""
    nz = np.asarray(Q) != 0
    benutzt = nz.any(axis=0) | nz.any(axis=1)
    return int((~benutzt).sum())


def maxcut_qubo(n: int, kanten) -> np.ndarray:
    """E(x) = -Schnitt(x): Q_ii = -(gewichteter Grad), Q_ij = +2 w (Schnitt einer Kante = x_i + x_j - 2 x_i x_j)."""
    Q = np.zeros((n, n))
    for i, j, w in kanten:
        Q[i, i] -= w
        Q[j, j] -= w
        Q[min(i, j), max(i, j)] += 2.0 * w
    return Q


def maxcut_ising_direkt(n: int, kanten):
    """Direkt aus dem Graphen (ohne Umrechnung): J_ij = w / 2, kein Feld, c = -(Summe der Gewichte) / 2. Rückgabe (h, J, c)."""
    J = np.zeros((n, n))
    for i, j, w in kanten:
        J[min(i, j), max(i, j)] += w / 2.0
    return np.zeros(n), J, -sum(w for _, _, w in kanten) / 2.0


def npp_qubo(a):
    """Zahlenpartition: E(x) = (sum a_i s_i)^2 mit s = 2x - 1. Q_ii = 4 a_i^2 - 4 A a_i, Q_ij = 8 a_i a_j, c = A^2 (A = Summe). Rückgabe (Q, c).
    Der Matrixprüfer (Aufzählung in float64) ist nur bis b = 20 exakt; darüber ValueError."""
    if max(a) > (1 << B_MATRIX_MAX):
        raise ValueError(f"Matrixprüfer der Zahlenpartition nur für Zahlen bis 2^{B_MATRIX_MAX} (float64 wäre nicht mehr exakt).")
    n = len(a)
    A = sum(a)
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = 4.0 * a[i] * a[i] - 4.0 * A * a[i]
        for j in range(i + 1, n):
            Q[i, j] = 8.0 * a[i] * a[j]
    return Q, float(A) ** 2


def npp_ising_direkt(a):
    """Direkt aus der Definition (sum a_i s_i)^2 = sum a_i^2 + 2 sum_{i<j} a_i a_j s_i s_j: h = 0, J_ij = 2 a_i a_j, c = sum a_i^2. Rückgabe (h, J, c)."""
    n = len(a)
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            J[i, j] = 2.0 * a[i] * a[j]
    return np.zeros(n), J, float(sum(v * v for v in a))


def mis_qubo(n: int, kanten, A: float = 2.0, gewichte=None) -> np.ndarray:
    """Unabhängige Menge: E(x) = -sum w_i x_i + A sum_{Kanten} x_i x_j (ungewichtet: w_i = 1). Kanten als (i, j) oder (i, j, w); das Kantengewicht zählt nicht."""
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = -1.0 if gewichte is None else -float(gewichte[i])
    for e in kanten:
        Q[min(e[0], e[1]), max(e[0], e[1])] += A
    return Q


def mis_ising_direkt(n: int, kanten, A: float = 2.0):
    """Unabhängige Menge ungewichtet, von Hand eingesetzt: h_i = -1/2 + A deg_i / 4, J_ij = A / 4, c = -n/2 + A m / 4. Rückgabe (h, J, c)."""
    h = np.full(n, -0.5)
    J = np.zeros((n, n))
    for e in kanten:
        i, j = min(e[0], e[1]), max(e[0], e[1])
        J[i, j] += A / 4.0
        h[i] += A / 4.0
        h[j] += A / 4.0
    return h, J, -n / 2.0 + A * len(kanten) / 4.0


def bisektion_qubo(n: int, kanten, A: float):
    """Bisektion: E(x) = Schnittkanten + A (sum x - n/2)^2 (n gerade). Q_ii = Grad_i + A (1 - n), Q_ij = 2 A - 2 [ij Kante], c = A n^2 / 4. Rückgabe (Q, c)."""
    if n % 2:
        raise ValueError("Bisektion verlangt eine gerade Knotenzahl.")
    h = n // 2
    grad = np.zeros(n)
    Q = np.zeros((n, n))
    for e in kanten:
        i, j = min(e[0], e[1]), max(e[0], e[1])
        grad[i] += 1
        grad[j] += 1
        Q[i, j] -= 2.0
    for i in range(n):
        Q[i, i] = grad[i] + A * (1 - 2 * h)
        for j in range(i + 1, n):
            Q[i, j] += 2.0 * A
    return Q, float(A) * h * h
