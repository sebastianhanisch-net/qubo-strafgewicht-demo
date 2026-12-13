"""Einheiten von qsg_probleme, qsg_threshold, qsg_slack, qsg_rules an den Handbeispielen A bis E (von Hand nachgerechnet, Aufzählung aus der Definition).

Die Handbeispiele sind erfunden; jede Zahl ist hier aus der Definition (Schleifen über alle Zustände, exakte Brüche) bestätigt."""

import itertools
import math
from fractions import Fraction

import pytest

import qsg_constants as C
import qsg_probleme as P
import qsg_rules as R
import qsg_slack as SL
import qsg_threshold as T

A_, B_, C_, D_, E_ = (P.HAND[k] for k in C.HAND_NAMEN)


def brute(p: P.Problem):
    """Alle (f, pen) aus der Definition, ohne Feldzugriff."""
    return [P.f_pen(p, x) for x in itertools.product((0, 1), repeat=p.n)]


def test_hand_namen_stimmen_mit_den_instanzen_ueberein():
    assert tuple(P.HAND) == C.HAND_NAMEN


def test_alle_f_pen_gegen_die_definition():
    for p in (A_, B_, C_, D_, E_, P.make_problem("mis", 9, 3, 5), P.make_problem("bis", 8, 3, 5), P.make_problem("knap", 8, seed=3)):
        f, pen = P.alle_f_pen(p)
        ref = brute(p)
        # Zustand z hat Bit i = x_i (kleinstes Bit zuerst); itertools.product zählt das erste Element am langsamsten
        for z in range(1 << p.n):
            x = tuple((z >> i) & 1 for i in range(p.n))
            assert (int(f[z]), int(pen[z])) == P.f_pen(p, x)
        assert len(ref) == 1 << p.n


def test_handbeispiel_a_pfad():
    a = T.analyse(A_)
    assert (a["opt"], a["a_roh"], a["a_stern"]) == (-6, 2, 2)
    assert a["bestimmend"] == [2]  # die Stufe mit zwei verletzten Kanten bestimmt A*
    assert (A_.skala(), A_.a_th(), A_.spanne()) == (4, 3, 10)
    g = P.grundzustaende(A_, 2)
    assert (g["anzahl"], g["unzulaessig"]) == (2, 1)  # {1,3} und {1,2,3}
    g = P.grundzustaende(A_, Fraction(3, 2))
    assert (g["anzahl"], g["unzulaessig"]) == (1, 1)
    g = P.grundzustaende(A_, 3)
    assert (g["anzahl"], g["unzulaessig"]) == (1, 0)


def test_handbeispiel_a_luecke_und_spreizung():
    for A in (4, 8, 100):
        g = P.grundzustaende(A_, A)
        assert g["e1"] - g["e0"] == 2  # absolute Lücke ist von A unabhängig
    lin, quad, c0 = P.qubo(A_, 4)
    assert P.spreizung(lin, quad) == Fraction(4, 3)
    lin, quad, c0 = P.qubo(A_, 100)
    assert P.spreizung(lin, quad) == Fraction(100, 3)


def test_handbeispiel_b_dreiecke():
    a = T.analyse(B_)
    assert (a["opt"], a["a_roh"]) == (1, Fraction(1, 9))
    assert (B_.skala(), B_.a_th(), B_.spanne()) == (3, 3, 28)
    assert R.ueberschuss(3, a["a_roh"]) == 27 and R.ueberschuss(28, a["a_roh"]) == 252
    g = P.grundzustaende(B_, Fraction(1, 9))
    assert (g["anzahl"], g["unzulaessig"]) == (4, 2)  # zwei gute Zerlegungen, zwei unzulässige (keiner / alle gewählt)
    g = P.grundzustaende(B_, Fraction(1, 9) + Fraction(1, 1000))
    assert (g["anzahl"], g["unzulaessig"]) == (2, 0)


def test_handbeispiel_c_rucksack_und_schlupf():
    a = T.analyse(C_)
    assert (a["opt"], a["a_roh"]) == (-16, 2) and C_.skala() == 8
    v = SL.vielfachheit_alle(C_)
    assert [(v[k]["n_opt"], v[k]["g"]) for k in SL.KODIERUNGEN] == [(1, 1), (1, 1), (1, 9)]
    assert P.schlupf_koeffizienten(9, "binär") == [1, 2, 4, 8] and P.schlupf_koeffizienten(9, "begrenzt") == [1, 2, 4, 2]
    assert [SL.kopplungen(C_, k) for k in (None, "begrenzt", "unär", "binär")] == [6, 28, 78, 28]


def test_handbeispiel_d_und_e():
    a = T.analyse(D_)
    assert (a["opt"], a["a_roh"], D_.skala()) == (-1, 1, 1)
    assert P.grundzustaende(D_, 1)["anzahl"] == 3 and P.grundzustaende(D_, 1)["unzulaessig"] == 1
    a = T.analyse(E_)
    assert (a["opt"], a["a_roh"], a["a_stern"]) == (0, 0, 0)
    assert P.grundzustaende(E_, 0)["unzulaessig"] >= 1 and P.grundzustaende(E_, Fraction(1, 100))["unzulaessig"] == 0


def test_stufen_dp_gleich_aufzaehlung_beim_rucksack():
    for s in range(12):
        p = P.make_problem("knap", 9, seed=s)
        assert T.stufen_dp(p) == T.stufen_aufzaehlung(p)


def test_qubo_gleich_f_plus_a_pen_in_allen_zustaenden():
    for p in (A_, B_, D_, E_, P.make_problem("mis", 8, 3, 2), P.make_problem("bis", 8, 3, 2)):
        for A in (Fraction(3, 2), Fraction(7)):
            lin, quad, c0 = P.qubo(p, A)
            for x in itertools.product((0, 1), repeat=p.n):
                f, pen = P.f_pen(p, x)
                assert P.qubo_energie(lin, quad, c0, x) == f + A * pen


def test_qubo_rucksack_mit_schlupf_gleich_definition():
    p = C_
    for kod in SL.KODIERUNGEN:
        co = P.schlupf_koeffizienten(p.C, kod)
        lin, quad, c0 = P.qubo(p, 3, kod)
        for x in itertools.product((0, 1), repeat=p.n + len(co)):
            xs, y = x[: p.n], x[p.n :]
            Wt = sum(p.w[i] * xs[i] for i in range(p.n)) + sum(c * b for c, b in zip(co, y))
            ref = -sum(p.v[i] * xs[i] for i in range(p.n)) + 3 * (Wt - p.C) ** 2
            assert P.qubo_energie(lin, quad, c0, x) == ref


def test_erzeuger_sind_reproduzierbar_und_zufalls_seed_aendert_die_instanz():
    assert P.make_problem("mis", 12, 3, 35) == P.make_problem("mis", 12, 3, 35)
    assert P.make_problem("mis", 12, 3, 35) != P.make_problem("mis", 12, 3, 36)
    # gleiche Zufalls-Seeds geben denselben Graphen für gewichtete und ungewichtete Menge
    assert P.make_problem("mis", 12, 3, 35, gewichtet=False).edges == P.make_problem("mis", 12, 3, 35, gewichtet=True).edges


def test_rucksack_einheit_skaliert_gewichte_und_budget_gleich():
    p1, p3 = P.make_problem("knap", 9, seed=4), P.make_problem("knap", 9, seed=4, einheit=3)
    assert p3.w == tuple(3 * x for x in p1.w) and p3.v == p1.v and p3.C == 3 * p1.C
    a1, a3 = T.analyse(p1)["a_roh"], T.analyse(p3)["a_roh"]
    assert a3 == a1 / 9


def test_bisektion_verlangt_gerades_n_und_jede_instanz_hat_eine_kante():
    with pytest.raises(ValueError):
        P.make_problem("bis", 7, 3, 1)
    for s in range(30):
        assert P.make_problem("mis", 6, 1, s).edges
        assert P.make_problem("bis", 6, 1, s).edges


def test_a_th_ist_hinreichend_und_wird_nie_ueberschritten():
    for s in range(20):
        for p in (P.make_problem("mis", 10, 3, s), P.make_problem("bis", 10, 3, s)):
            a = T.analyse(p)
            assert a["a_stern"] <= p.a_th()
            assert math.isfinite(float(a["a_stern"]))
