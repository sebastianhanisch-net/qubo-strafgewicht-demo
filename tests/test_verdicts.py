"""Verdikte (reine Funktionen): jeder Zweig, und die Codefunktion gegen die Aufzählung der Grundzustände an einem A-Gitter.

Das Verdikt `code_threshold(A, A*roh)` sagt „gut“, „gleichstand“ oder „unzulaessig“; die Gegenprobe zählt dieselbe Aussage an der vollen Aufzählung aller Zustände
(`qsg_probleme.grundzustaende`) ab, ohne `qsg_threshold` zu benutzen."""

from fractions import Fraction as Fr

import pytest

import qsg_constants as C
import qsg_evaluation as EV
import qsg_probleme as P
import qsg_slack as SL
import qsg_threshold as T

A_GITTER = [Fr(0), Fr(1, 9), Fr(1, 2), Fr(3, 4), Fr(1), Fr(3, 2), Fr(2), Fr(3), Fr(4), Fr(5), Fr(8), Fr(100)]


def instanzen():
    hand = list(P.HAND.values())
    zufall = [P.make_problem("mis", 8, 3, 3, True), P.make_problem("mis", 9, 3, 4, False), P.make_problem("bis", 8, 3, 5), P.make_problem("knap", 6, seed=6)]
    return hand + zufall


@pytest.mark.parametrize("p", instanzen())
def test_verdikt_gegen_die_aufzaehlung_im_a_gitter(p):
    a_roh = T.analyse(p)["a_roh"]
    for A in A_GITTER:
        g = P.grundzustaende(p, A)
        gut = g["unzulaessig"] == 0 and g["nicht_optimal"] == 0
        code = EV.code_threshold(A, a_roh)
        if code == "gut":
            assert gut, (A, a_roh, g)
        elif code == "gleichstand":
            assert 0 < g["unzulaessig"] < g["anzahl"], (A, a_roh, g)
        else:
            assert g["unzulaessig"] == g["anzahl"], (A, a_roh, g)


def test_handbeispiel_e_hat_astern_roh_null_und_a_null_ist_gleichstand():
    e = P.HAND[C.HAND_NAMEN[4]]
    a = T.analyse(e)
    assert a["a_roh"] == 0 and a["a_stern"] == 0
    assert EV.code_threshold(0, a["a_roh"]) == "gleichstand"
    assert EV.code_threshold(Fr(1, 100), a["a_roh"]) == "gut"
    art, text = EV.verdict_threshold(0, a["a_roh"])
    assert art == "warning" and "Gleichstand" in text
    art, text = EV.verdict_threshold(Fr(1, 2), a["a_roh"])
    assert art == "success" and "A* = 0" in text


def test_erfundene_tabelle_mit_astern_roh_minus_zwei_jedes_a_ab_null_ist_gut():
    a_roh = T.astar_roh(-5, {1: -3})  # (opt - f) / k = (-5 + 3) / 1
    assert a_roh == -2 and T.astar_anzeige(a_roh) == 0
    assert EV.code_threshold(0, a_roh) == "gut"
    art, text = EV.verdict_threshold(0, a_roh)
    assert art == "success" and "A* ≤ 0" in text


def test_ohne_unzulaessigen_zustand_genuegt_jedes_a():
    p = P.Problem("mis", 2, edges=(), w=(1, 1))
    a = T.analyse(p)
    assert a["a_roh"] is None
    assert EV.code_threshold(0, None) == "gut"
    art, text = EV.verdict_threshold(0, None)
    assert art == "success" and "keinen unzulässigen" in text


def test_negatives_a_ist_ein_fehler():
    with pytest.raises(ValueError):
        EV.code_threshold(-1, Fr(1))


def test_verdikt_texte_der_drei_faelle_am_pfad(pfad):
    a_roh = T.analyse(pfad)["a_roh"]
    assert a_roh == 2
    assert EV.verdict_threshold(Fr(3, 2), a_roh)[0] == "error"
    assert EV.verdict_threshold(Fr(2), a_roh)[0] == "warning"
    assert EV.verdict_threshold(Fr(3), a_roh)[0] == "success"
    art, text = EV.verdict_threshold(Fr(3), a_roh, P.grundzustaende(pfad, Fr(3)))
    assert "1 Grundzustand, davon 0 unzulässig" in text


def test_verdikt_regel_alle_drei_faelle(pfad, kante):
    a_pfad = T.analyse(pfad)["a_roh"]  # 2, S = 4
    art, text = EV.verdict_rule(Fr(4), a_pfad, "A = S")
    assert art == "success" and "Überschuss R ÷ A* = 2" in text  # S = 4, A* = 2
    a_kante = T.analyse(kante)["a_roh"]  # 1 = S
    assert EV.verdict_rule(Fr(1), a_kante, "A = S")[0] == "warning"
    assert EV.verdict_rule(Fr(1, 2), a_kante, "A = ½ S")[0] == "error"


# ----------------------------------------------------------------------------------------------------------------------- Schlupf
def test_schlupf_handbeispiel_c_binaer_gleich_unaer_mehr():
    c = P.HAND[C.HAND_NAMEN[2]]
    a = T.analyse(c)
    assert a["a_roh"] == 2
    vielf = SL.vielfachheit_alle(c)
    assert (vielf["binär"]["g"], vielf["begrenzt"]["g"], vielf["unär"]["g"]) == (1, 1, 9)
    art, text = EV.verdict_slack(vielf, Fr(3), a["a_roh"])
    assert art == "warning" and "unär" in text.split("mehr Grundzustände als optimale Auswahlen:")[1].split(".")[0]


def test_schlupf_zweige():
    gleich = {k: {"g": 2, "n_opt": 2} for k in SL.KODIERUNGEN}
    assert EV.verdict_slack(gleich, Fr(3), Fr(2))[0] == "success"
    mehr = {**gleich, "unär": {"g": 6, "n_opt": 2}}
    assert EV.verdict_slack(mehr, Fr(3), Fr(2))[0] == "warning"
    assert EV.verdict_slack(mehr, Fr(2), Fr(2))[0] == "info"  # A <= A*: nicht definiert
    assert EV.verdict_slack(mehr, Fr(1), Fr(2))[0] == "info"
    assert EV.code_slack(1, 2, Fr(3), Fr(2)) == "zaehlfehler"
    with pytest.raises(ValueError):
        EV.verdict_slack({**gleich, "binär": {"g": 1, "n_opt": 2}}, Fr(3), Fr(2))
    assert EV.verdict_slack(gleich, Fr(1), None)[0] == "success"  # ohne unzulässigen Zustand ist jedes A größer


# ----------------------------------------------------------------------------------------------------------------------- Suchkosten
def test_code_search_alle_zweige():
    cs = EV.code_search
    assert cs(0.1, 0.03, 0.02, 0.01) == "nicht_auswertbar"  # beide unter 0,5
    assert cs(0.9, 0.03, 0.88, 0.03) == "kein_unterschied"  # Änderung 0,02 <= 2 kombinierte SE
    assert cs(0.99, 0.01, 0.93, 0.01) == "klein_faellt"  # 0,06 < 0,10, aber > 2 kombinierte SE
    assert cs(0.8, 0.01, 0.87, 0.01) == "klein_steigt"
    assert cs(0.95, 0.01, 0.20, 0.01) == "faellt"
    assert cs(0.02, 0.01, 0.9, 0.01) == "steigt"
    assert cs(0.5, 0.0, 0.3, 0.0) == "faellt"  # genau an der Auswertbarkeitsgrenze: max = 0,5 ist nicht unter 0,5
    assert cs(0.1, 0.0, 0.2, 0.0, loesbar=0.0) == "steigt"


def test_verdict_search_art_und_text_je_code():
    art, text = EV.verdict_search("Tabu", 0.95, 0.03, 0.2, 0.03, "1,5", "20")
    assert art == "error" and "fällt" in text and "0,950" in text and "0,200" in text
    assert EV.verdict_search("Tabu", 0.9, 0.03, 0.89, 0.03, "1,5", "20")[0] == "success"
    assert EV.verdict_search("Tabu", 0.1, 0.03, 0.05, 0.03, "1,5", "20")[0] == "info"
    assert EV.verdict_search("Annealing", 0.1, 0.01, 0.9, 0.01, "1,5", "20")[0] == "success"
    assert EV.verdict_search("Annealing", 0.99, 0.01, 0.93, 0.01, "1,5", "20")[0] == "info"


def test_abstimmung_ohne_auswertbarkeitsbedingung():
    art, text = EV.verdict_abstimmung("Annealing", 0.046, 0.022, 0.104, 0.061, "20")
    assert art == "success" and "kein erkennbarer Unterschied" in text  # Änderung 0,058 <= 2 * 0,065
    assert "steigt" in EV.verdict_abstimmung("Annealing", 0.002, 0.002, 0.925, 0.034, "20")[1]


# ----------------------------------------------------------------------------------------------------------------------- Rauschen
def zeilen(*paare):
    return [(F, s, t, 0.01) for F, s, t in paare]


def test_code_noise_alle_zweige():
    cn = EV.code_noise
    assert cn(zeilen((1, 0.5, 0.9), (2, 0.6, 0.8)))[0] == "kein_sauberer_bereich"
    assert cn(zeilen((1, 1.0, 0.98), (2, 1.0, 0.40)))[:2] == ("fenster", "schadet_deutlich")
    assert cn(zeilen((1, 1.0, 0.70), (2, 1.0, 0.60)))[:2] == ("kein_fenster", "schadet_schwach")
    assert cn(zeilen((1, 1.0, 0.04), (2, 1.0, 0.001)))[:2] == ("rauschen_dominiert", "schadet_schwach")
    assert cn(zeilen((1, 1.0, 0.98), (2, 1.0, 0.98)))[:2] == ("fenster", "kein_einfluss")
    code, wirkung, unsauber = cn(zeilen((0.5, 0.2, 0.97), (1, 1.0, 0.7), (2, 1.0, 0.1)))
    assert code == "kein_fenster" and unsauber  # Treffer >= 0,95 nur dort, wo der saubere Grundzustand fehlt


def test_verdict_noise_arten_und_der_hinweis_auf_unsauberen_rand():
    assert EV.verdict_noise(zeilen((1, 1.0, 0.98), (2, 1.0, 0.40)))[0] == "success"
    assert EV.verdict_noise(zeilen((1, 1.0, 0.70), (2, 1.0, 0.60)))[0] == "info"
    assert EV.verdict_noise(zeilen((1, 1.0, 0.04), (2, 1.0, 0.001)))[0] == "error"
    assert EV.verdict_noise(zeilen((1, 0.5, 0.9)))[0] == "info"
    assert "nicht sauber" in EV.verdict_noise(zeilen((0.5, 0.2, 0.97), (1, 1.0, 0.7), (2, 1.0, 0.1)))[1]


# ----------------------------------------------------------------------------------------------------------------------- Faustregel, Einheit
def test_faust_verdikt_verschieden_und_aehnlich():
    s1 = {"ok": {"A = S": 0.1, "A = 1,5 S": 1.0}, "ueberschuss": {"A = S": 1.0}}
    s2 = {"ok": {"A = S": 1.0, "A = 1,5 S": 1.0}, "ueberschuss": {"A = S": 10.0}}
    assert EV.code_faust({"a": s1, "b": s2}) == "verschieden"
    assert EV.code_faust({"a": s2, "b": {**s2, "ueberschuss": {"A = S": 12.0}}}) == "aehnlich"
    assert EV.code_faust({"a": s1, "b": {**s1, "ok": {"A = S": 0.2, "A = 1,5 S": 1.0}, "ueberschuss": {"A = S": 40.0}}}) == "verschieden"  # Anteile nur 0,1 auseinander, aber Überschuss 40-fach
    assert EV.code_faust({"a": s1, "b": {**s1, "ok": {"A = S": 0.5, "A = 1,5 S": 1.0}}}) == "verschieden"  # Anteile 0,4 auseinander, Überschuss gleich
    assert EV.verdict_faust({"a": s1, "b": s2})[0] == "info" and "verschieden" in EV.verdict_faust({"a": s1, "b": s2})[1]
    assert "ähnlich" in EV.verdict_faust({"a": s2, "b": s2})[1]


def test_skala_verdikt():
    sk = {"instanzen": 2000, "urteil": "erklaert", "je_k": {"1": {"ok_viertel_vmax": 0.6}, "4": {"ok_viertel_vmax": 1.0}}}
    assert EV.code_skala(sk) == "einheit" and EV.verdict_skala(sk)[0] == "info"
    assert EV.code_skala({**sk, "urteil": "nicht"}) == "offen" and EV.verdict_skala({**sk, "urteil": "nicht"})[0] == "warning"


def test_zahl_schreibweise():
    assert EV.zahl(Fr(1, 9)) == "1/9 ≈ 0,111"
    assert EV.zahl(Fr(3, 2)) == "1,5"
    assert EV.zahl(Fr(2)) == "2"
    assert EV.zahl_kurz(Fr(1, 9)) == "0,111"


def test_zustandstabelle_pfad(pfad):
    z = EV.zustandstabelle(pfad, [Fr(3, 2), Fr(2), Fr(3)])
    assert len(z) == 8
    zeile = {r["Auswahl"]: r for r in z}
    assert zeile["{1, 2, 3}"]["Zielwert f"] == -10 and zeile["{1, 2, 3}"]["Strafstufe"] == 2
    assert zeile["{1, 2, 3}"]["E bei A = 1,5"] == "-7" and zeile["{1, 2, 3}"]["E bei A = 2"] == "-6" and zeile["{1, 2, 3}"]["E bei A = 3"] == "-4"
    assert zeile["{1, 3}"]["E bei A = 2"] == "-6" and zeile["{1, 3}"]["zulässig"] == "ja"
