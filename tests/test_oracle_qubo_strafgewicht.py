"""Orakel-Tests (DEMO-PLAYBOOK §11a/§12): A* auf unabhängigem Weg bestimmt, QUBO und Ising gegen die Definition, Schlupf-Vielfachheit gegen die volle Aufzählung über
Auswahl und Schlupfbits, Eigenschaftstests. Die Prüfer lesen die Definition (`f_pen`, Aufzählung), nicht den Code, den sie prüfen."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import qsg_constants as C
import qsg_model as M
import qsg_noise as N
import qsg_probleme as P
import qsg_slack as SL
import qsg_threshold as T


def _gut_bei(p, A):
    g = P.grundzustaende(p, A)
    return g["unzulaessig"] == 0 and g["nicht_optimal"] == 0


def _astern_halbierung(p):
    """A*roh auf zweitem Weg: Halbieren über A mit der Entscheidung aus der vollen Aufzählung (20 Schritte: Nenner bis 2^20, damit int64 reicht)."""
    return T.halbierung_ueber_a(lambda A: _gut_bei(p, A), schritte=20)


def _instanzen():
    return [P.HAND[C.HAND_NAMEN[0]], P.HAND[C.HAND_NAMEN[1]], P.HAND[C.HAND_NAMEN[2]], P.HAND[C.HAND_NAMEN[3]], P.HAND[C.HAND_NAMEN[4]],
            P.make_problem("mis", 9, 3, 11, True), P.make_problem("mis", 9, 3, 12, False), P.make_problem("bis", 10, 3, 13), P.make_problem("knap", 7, seed=14)]


@pytest.mark.parametrize("p", _instanzen())
def test_astern_aufzaehlung_gegen_halbieren_ueber_a(p):
    a_roh = T.analyse(p)["a_roh"]
    lo, hi = _astern_halbierung(p)
    assert lo <= a_roh <= hi or (a_roh < 0 and hi == 0), (lo, a_roh, hi)  # a_roh < 0: schon A = 0 genügt, die Halbierung meldet (0, 0)
    if a_roh >= 0:
        assert hi - lo < Fr(1, 10000)


def _milp_mis_min(p, A: Fr) -> float:
    """Kleinste Energie -W(x) + A * (verletzte Kanten) per milp (y_e >= x_i + x_j - 1), eigener Aufbau aus der Definition."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    n, m = p.n, len(p.edges)
    rows = []
    for e, (i, j) in enumerate(p.edges):
        r = np.zeros(n + m)
        r[i], r[j], r[n + e] = 1, 1, -1
        rows.append(r)
    c = np.concatenate([-np.array(p.w, float), float(A) * np.ones(m)])
    res = milp(c, constraints=LinearConstraint(np.array(rows), -np.inf, 1), integrality=np.concatenate([np.ones(n), np.zeros(m)]), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    return float(res.fun)


@pytest.mark.parametrize("seed", [21, 22, 23, 24])
def test_astern_gegen_milp_bei_der_unabhaengigen_menge(seed):
    p = P.make_problem("mis", 11, 3, seed, True)
    a = T.analyse(p)
    opt, a_roh = a["opt"], a["a_roh"]
    eps = Fr(1, 100)
    assert abs(_milp_mis_min(p, a_roh + eps) - opt) < 1e-6  # darüber: der Grundzustand hat die Energie des Optimums
    assert _milp_mis_min(p, a_roh - eps) < opt - 1e-9  # darunter: ein unzulässiger Zustand ist besser
    assert abs(_milp_mis_min(p, a_roh) - opt) < 1e-6  # genau auf A*: gleiche Energie (Gleichstand)


@pytest.mark.parametrize("p", [P.HAND[C.HAND_NAMEN[0]], P.HAND[C.HAND_NAMEN[1]], P.HAND[C.HAND_NAMEN[3]], P.make_problem("mis", 8, 3, 31, True), P.make_problem("bis", 8, 3, 32)])
def test_qubo_ising_und_definition_stimmen_in_allen_zustaenden(p):
    A = Fr(3)
    lin, quad, c0 = P.qubo(p, A)
    Q = np.zeros((p.n, p.n))
    for i in range(p.n):
        Q[i, i] = float(lin[i])
    for (i, j), v in quad.items():
        Q[i, j] += float(v)
    E = M.energien_qubo(Q, float(c0))
    f, pen = P.alle_f_pen(p)
    assert np.array_equal(E, f + 3 * pen)
    h, J, cc = M.qubo_zu_ising(Q, float(c0))
    assert np.allclose(M.energien_ising(h, J, cc), E)  # Ising = QUBO bis auf die Konstante, die in cc steckt
    hn, Jn, cn = N.qubo_zu_ising(lin, quad, c0)  # die eigene Umrechnung der Rausch-Messung gegen die Kopie aus Stück 1
    assert np.allclose([float(x) for x in hn], h) and float(cn) == pytest.approx(cc)
    for (i, j), v in Jn.items():
        assert float(v) == pytest.approx(J[i, j])


@pytest.mark.parametrize("kod", SL.KODIERUNGEN)
def test_rucksack_qubo_minimiert_ueber_den_schlupf_zur_strafe(kod):
    p = P.HAND[C.HAND_NAMEN[2]]
    A = Fr(3)
    lin, quad, c0 = P.qubo(p, A, kod)
    nq = len(lin)
    Q = np.zeros((nq, nq))
    for i in range(nq):
        Q[i, i] = float(lin[i])
    for (i, j), v in quad.items():
        Q[i, j] += float(v)
    E = M.energien_qubo(Q, float(c0)).reshape(-1)
    f, pen = P.alle_f_pen(p)
    for x in range(1 << p.n):
        e_min = min(E[x + (y << p.n)] for y in range(1 << (nq - p.n)))
        assert e_min == pytest.approx(f[x] + 3 * pen[x]), (kod, x)


def _grundzustaende_voll(p, kod, A):
    lin, quad, c0 = P.qubo(p, A, kod)
    nq = len(lin)
    Q = np.zeros((nq, nq))
    for i in range(nq):
        Q[i, i] = float(lin[i])
    for (i, j), v in quad.items():
        Q[i, j] += float(v)
    E = M.energien_qubo(Q, float(c0))
    emin = E.min()
    return emin, int(np.sum(np.abs(E - emin) < 1e-9))


def test_schlupf_vielfachheit_gegen_die_volle_aufzaehlung_handbeispiel_c():
    p = P.HAND[C.HAND_NAMEN[2]]
    opt = T.analyse(p)["opt"]
    for kod, g in zip(SL.KODIERUNGEN, (1, 1, 9)):
        emin, anzahl = _grundzustaende_voll(p, kod, Fr(3))
        assert emin == pytest.approx(opt) and anzahl == g == SL.vielfachheit(p, kod)["g"]


def _kleine_instanzen(anzahl=8, c_max=6, ab=200):
    """Die ersten `anzahl` Zufallsinstanzen mit Budget höchstens c_max (die Aufzählung über Auswahl und unären Schlupf hat 2^(8 + C) Zustände)."""
    out, s = [], ab
    while len(out) < anzahl:
        p = SL.make_klein(0.3, s)
        s += 1
        if p.C <= c_max:
            out.append((s - 1, p))
    return out


def test_schlupf_vielfachheit_gegen_die_volle_aufzaehlung_zufallsinstanzen():
    for seed, p in _kleine_instanzen():
        A = Fr(2 * max(p.v))
        opt = T.analyse(p)["opt"]
        for kod in SL.KODIERUNGEN:
            emin, anzahl = _grundzustaende_voll(p, kod, A)
            assert emin == pytest.approx(opt)
            assert anzahl == SL.vielfachheit(p, kod)["g"], (seed, kod)


def test_astern_ist_in_allen_kodierungen_gleich_dem_dp_wert():
    """A* aus der vollen (x, y)-Aufzählung: knapp darunter gewinnt Unzulässiges, knapp darüber nicht, für jede Kodierung; der DP-Wert ist A*roh."""
    p = P.HAND[C.HAND_NAMEN[2]]
    a = T.analyse(p)
    assert a["a_roh"] == 2
    for kod in SL.KODIERUNGEN:
        unten, _ = _grundzustaende_voll(p, kod, a["a_roh"] - Fr(1, 100))
        oben, _ = _grundzustaende_voll(p, kod, a["a_roh"] + Fr(1, 100))
        assert unten < a["opt"] - 1e-9
        assert oben == pytest.approx(a["opt"])


@pytest.mark.parametrize("k", [2, 3, 4])
def test_gewichtseinheit_teilt_astern_durch_k_quadrat(k):
    for seed in range(5):
        a1 = T.analyse(SL.make_klein(0.5, seed))["a_roh"]
        ak = T.analyse(SL.make_klein(0.5, seed, einheit=k))["a_roh"]
        assert ak == a1 / (k * k)


def test_astern_waechst_linear_mit_dem_zielwert():
    """A*(c · f) = c · A*: Gewichte der unabhängigen Menge und Werte des Rucksacks mal c (Strafe unverändert)."""
    m = P.make_problem("mis", 10, 3, 41, True)
    m3 = P.Problem("mis", m.n, edges=m.edges, w=tuple(3 * x for x in m.w))
    assert T.analyse(m3)["a_roh"] == 3 * T.analyse(m)["a_roh"]
    k = P.make_problem("knap", 8, seed=42)
    k3 = P.Problem("knap", k.n, w=k.w, v=tuple(3 * x for x in k.v), C=k.C)
    assert T.analyse(k3)["a_roh"] == 3 * T.analyse(k)["a_roh"]


def test_astern_aendert_sich_nicht_beim_umnummerieren_der_knoten():
    for kind in ("mis", "bis"):
        p = P.make_problem(kind, 10, 3, 51, True)
        perm = list(np.random.default_rng(5).permutation(p.n))
        edges = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j])) for i, j in p.edges))
        w = [0] * p.n
        for i in range(p.n):
            w[perm[i]] = p.w[i] if p.w else 0
        q = P.Problem(kind, p.n, edges=edges, w=tuple(w) if p.w else ())
        assert T.analyse(q)["a_roh"] == T.analyse(p)["a_roh"]


def test_bisektion_ist_spiegelsymmetrisch():
    """x -> 1 - x vertauscht die beiden Hälften: Zielwert und Strafe bleiben gleich."""
    p = P.make_problem("bis", 8, 3, 61)
    f, pen = P.alle_f_pen(p)
    spiegel = (1 << p.n) - 1 - np.arange(1 << p.n)
    assert np.array_equal(f, f[spiegel]) and np.array_equal(pen, pen[spiegel])


def test_hinreichende_schranke_liegt_nicht_unter_astern():
    for seed in range(1, 8):
        for kind in ("mis", "bis"):
            p = P.make_problem(kind, 10, 3, seed, True)
            assert T.analyse(p)["a_roh"] <= p.a_th()


def test_handbeispiel_rauschen_von_hand():
    """Handbeispiel A, σ = 0,03, Rauschen +1 Normalzahl auf den linearen Koeffizienten des Knotens 1: bei A = 4 bleibt {1, 3} Grundzustand (Index 5), bei A = 100 kippt er auf {2} (Index 2)."""
    p = P.HAND[C.HAND_NAMEN[0]]
    M3 = N.monome(3, "QUBO")
    z = np.array([1.0, 0, 0, 0, 0, 0])  # Reihenfolge: x1, x2, x3, dann die Paare (1,2), (1,3), (2,3)
    for A, erwartet in ((4, 0b101), (100, 0b010)):
        c, maske, cmax = N.koeffizientenvektor(p, Fr(A), "QUBO")
        assert cmax == A
        assert N.grundzustand_mit_rauschen(p, Fr(A), "QUBO", 0.03 * cmax * z * maske, M3) == erwartet
