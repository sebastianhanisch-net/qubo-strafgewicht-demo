"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste und größte Instanzen, Gleichstände, Nenner null, jeder Regler an seinen Grenzen."""

from fractions import Fraction as Fr

import pytest

import qsg_constants as C
import qsg_evaluation as EV
import qsg_probleme as P
import qsg_rules as R
import qsg_threshold as T


def test_ueberschuss_nenner_null_oder_negativ_oder_fehlend():
    assert R.ueberschuss(Fr(4), Fr(0)) is None  # A*roh = 0: kein Quotient
    assert R.ueberschuss(Fr(4), Fr(-2)) is None
    assert R.ueberschuss(Fr(4), None) is None
    assert R.ueberschuss(Fr(4), Fr(2)) == 2


def test_verdikt_regel_bei_astern_null_hat_keinen_ueberschuss():
    art, text = EV.verdict_rule(Fr(2), Fr(0), "A = S")
    assert art == "success" and "(A* ist höchstens 0)" in text and "Überschuss" not in text


def test_a_aus_faktor_bei_astern_null_und_ohne_unzulaessigen_zustand():
    assert EV.a_aus_faktor("3/2", Fr(2), 4) == (Fr(3), "A*")
    assert EV.a_aus_faktor("3/2", Fr(0), 4) == (Fr(6), "S")
    assert EV.a_aus_faktor("3/2", Fr(-1), 4) == (Fr(6), "S")
    assert EV.a_aus_faktor("3/2", None, 4) == (Fr(6), "S")
    assert EV.a_aus_faktor("0", Fr(2), 4)[0] == 0


def _verdikt_stimmt(art, g):
    if art == "success":
        assert g["unzulaessig"] == 0 and g["nicht_optimal"] == 0, g
    elif art == "warning":
        assert 0 < g["unzulaessig"] < g["anzahl"], g
    else:
        assert g["unzulaessig"] == g["anzahl"], g


@pytest.mark.parametrize("name", list(C.PROBLEME))
def test_jede_aufgabe_mit_jedem_faktor_laeuft_und_liefert_ein_verdikt(name):
    for f in C.A_FAKTOREN:
        a = EV.analyse(EV.Settings(problem=name, a_faktor=f))
        assert a["verdikt"][0] in ("success", "warning", "error")
        assert a["grund"]["anzahl"] >= 1
        assert set(a["regeln"]) == set(R.REGELN)
        _verdikt_stimmt(a["verdikt"][0], a["grund"])  # der Satz des Verdikts gegen die Aufzählung der Grundzustände
        for regel, (wert, (art, _)) in a["regeln"].items():
            _verdikt_stimmt(art, P.grundzustaende(a["p"], wert))


def test_kleinste_und_groesste_instanz_je_aufgabe():
    for s in (EV.Settings(problem=C.MIS_G, n_mis=C.N_MIS_MIN, grad=C.GRAD_MIN), EV.Settings(problem=C.MIS_U, n_mis=C.N_MIS_MAX, grad=C.GRAD_MAX),
              EV.Settings(problem=C.BIS, n_bis=C.N_BIS_MIN, grad=C.GRAD_MIN), EV.Settings(problem=C.BIS, n_bis=C.N_BIS_MAX, grad=C.GRAD_MAX),
              EV.Settings(problem=C.KNAP, n_knap=C.N_KNAP_MIN, einheit=C.EINHEIT_MAX), EV.Settings(problem=C.KNAP, n_knap=C.N_KNAP_MAX, einheit=C.EINHEIT_MIN)):
        a = EV.analyse(s)
        assert a["a_roh"] is not None and a["grund"]["anzahl"] >= 1


def test_mittlerer_grad_ueber_n_minus_1_gibt_den_vollstaendigen_graphen():
    p = P.make_problem("mis", 6, 8, 1, False)
    assert len(p.edges) == 15
    # vollständiger Graph, alle Gewichte 1: die beste zulässige Menge hat einen Knoten, opt = -1; zwei Knoten haben f = -2 und pen = 1: A* = 1
    a = T.analyse(p)
    assert a["opt"] == -1 and a["a_roh"] == 1


def test_bisektion_ungerades_n_wird_abgelehnt():
    with pytest.raises(ValueError):
        P.make_problem("bis", 7, 3, 1)


def test_gleichstand_exakt_bei_bruechen_ohne_gleitkomma():
    """A* = 1/9 (Handbeispiel B): 1/9 ist als Gleitkommazahl nicht darstellbar; der Vergleich in Brüchen entscheidet trotzdem richtig."""
    b = P.HAND[C.HAND_NAMEN[1]]
    a = T.analyse(b)["a_roh"]
    assert a == Fr(1, 9)
    assert EV.code_threshold(Fr(1, 9), a) == "gleichstand" and EV.code_threshold(Fr(1, 9) + Fr(1, 10**9), a) == "gut" and EV.code_threshold(Fr(1, 9) - Fr(1, 10**9), a) == "unzulaessig"
    assert EV.zahl(a) == "1/9 ≈ 0,111"


def test_alle_zustaende_unzulaessig_ausser_einem_rucksack_mit_budget_null_gewicht():
    """Rucksack, dessen Budget kein Gegenstand erfüllt (alle Gewichte über C): nur der leere Rucksack ist zulässig, opt = 0."""
    p = P.Problem("knap", 3, w=(5, 6, 7), v=(4, 5, 6), C=4)
    a = T.analyse(p)
    assert a["opt"] == 0
    assert a["a_roh"] == 4  # (opt - f) / pen je Stufe von Hand: 4/1 (Gewicht 5), 5/4 (6), 6/9 (7), 9/49 (5 + 6), ...; das Maximum ist 4


def test_rucksack_ohne_unzulaessigen_zustand_hat_astern_none():
    p = P.Problem("knap", 2, w=(1, 2), v=(3, 4), C=10)
    a = T.analyse(p)
    assert a["a_roh"] is None and a["a_stern"] == 0 and EV.verdict_threshold(0, None)[0] == "success"


def test_gewichtseinheit_eins_und_vier_haben_dieselbe_auswahl_der_optimalen_zustaende():
    p1 = P.make_problem("knap", 8, seed=3, einheit=1)
    p4 = P.make_problem("knap", 8, seed=3, einheit=4)
    assert T.analyse(p1)["opt"] == T.analyse(p4)["opt"]
