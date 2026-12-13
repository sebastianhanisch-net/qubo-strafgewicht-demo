"""Voreinstellungen: Vollständigkeit, gültige Werte, und für jede: das Verdikt passt zum Titel (DEMO-PLAYBOOK §2, Auftrag Stück 2).

Die Zufalls-Seeds stammen aus `tools/qsg_finde_seeds.py` (Kriterien vorab im Kopf); hier werden die Titel gegen die Auswertung gehalten, ohne die App zu starten."""

from fractions import Fraction as Fr

import pytest

import qsg_constants as C
import qsg_daten as D
import qsg_evaluation as EV
import qsg_presets as P
import qsg_threshold as T


def _settings(name):
    return EV.Settings(**C.PRESETS[name])


def test_jede_voreinstellung_hat_hilfetext_und_gueltige_werte():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert C.PRESET_HELP[name]
        for key, value in preset.items():
            spec = P.SETTING_SPECS[key]  # unbekannter Schlüssel: KeyError
            if spec.choices is not None:
                assert value in spec.choices, (name, key, value)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)
    assert next(iter(C.PRESETS)) == C.PRESET_STANDARD


def test_standard_voreinstellung_ist_die_standardeinstellung_und_keine_zwei_gleichen():
    assert _settings(C.PRESET_STANDARD) == EV.Settings()
    gesamt = [tuple(sorted({**{k: s.default for k, s in P.SETTING_SPECS.items()}, **v}.items())) for v in C.PRESETS.values()]
    assert len(set(gesamt)) == len(gesamt)


def test_settings_felder_sind_die_schluessel_der_regler():
    assert set(EV.Settings.__dataclass_fields__) == set(P.SETTING_SPECS)


def test_zufalls_seeds_der_voreinstellungen_haben_die_im_kopf_von_qsg_finde_seeds_genannte_eigenschaft():
    a = EV.analyse(EV.Settings())  # Standardfall: 0 < A* < S
    assert 0 < a["a_roh"] < a["p"].skala()
    a = EV.analyse(_settings(C.PRESET_MENGE_U))
    assert a["a_roh"] == a["p"].skala() == 1
    a = EV.analyse(_settings(C.PRESET_BISEKTION))
    assert 8 <= Fr(a["p"].skala()) / a["a_roh"] <= 14


# --------------------------------------------------------------------------------------------- Verdikt gegen Titel
def test_pfad_unter_astern_unzulaessiges_gewinnt():
    a = EV.analyse(_settings(C.PRESET_PFAD_UNTER))
    assert a["a_roh"] == 2 and a["A"] == Fr(3, 2)
    assert a["verdikt"][0] == "error" and a["grund"]["unzulaessig"] == a["grund"]["anzahl"] == 1


def test_pfad_genau_astern_gleichstand():
    a = EV.analyse(_settings(C.PRESET_PFAD_GLEICH))
    assert a["A"] == a["a_roh"] == 2
    assert a["verdikt"][0] == "warning" and (a["grund"]["anzahl"], a["grund"]["unzulaessig"]) == (2, 1)


def test_pfad_ueber_astern_nur_noch_ein_grundzustand():
    a = EV.analyse(_settings(C.PRESET_PFAD_GUT))
    assert a["A"] == 3
    assert a["verdikt"][0] == "success" and (a["grund"]["anzahl"], a["grund"]["unzulaessig"]) == (1, 0)


def test_kante_a_gleich_s_ist_nur_ein_gleichstand():
    a = EV.analyse(_settings(C.PRESET_KANTE))
    p = a["p"]
    assert a["A"] == p.skala() == a["a_roh"] == 1
    assert a["verdikt"][0] == "warning" and a["regeln"]["A = S"][1][0] == "warning" and a["grund"]["unzulaessig"] == 1


def test_getrennte_kanten_astern_null_jedes_a_ueber_null_genuegt():
    a = EV.analyse(_settings(C.PRESET_GETRENNT))
    assert a["a_roh"] == 0 and a["A"] > 0
    assert a["verdikt"][0] == "success" and a["grund"]["unzulaessig"] == 0
    assert EV.verdict_threshold(0, a["a_roh"])[0] == "warning"


def test_ungewichtete_menge_a_gleich_s_ist_nur_gleichstand_und_die_regel_sagt_es():
    a = EV.analyse(_settings(C.PRESET_MENGE_U))
    assert a["verdikt"][0] == "warning" and a["regeln"]["A = S"][1][0] == "warning"
    assert a["regeln"]["A = 1,5 S"][1][0] == "success"


def test_bisektion_a_gleich_s_weit_ueber_astern():
    a = EV.analyse(_settings(C.PRESET_BISEKTION))
    art, text = a["regeln"]["A = S"][1]
    assert art == "success" and a["verdikt"][0] == "success"
    assert Fr(a["p"].skala()) / a["a_roh"] >= 8 and "Überschuss R ÷ A* = 8" in text


def test_rucksack_einheit_vier_teilt_astern_durch_sechzehn():
    s = _settings(C.PRESET_EINHEIT)
    a = EV.analyse(s)
    eins = EV.analyse(EV.Settings(**{**C.PRESETS[C.PRESET_EINHEIT], "einheit": 1}))
    assert s.einheit == 4 and a["a_roh"] == eins["a_roh"] / 16 and eins["a_roh"] >= 2
    assert a["verdikt"][0] == "success"


def test_schlupf_handbeispiel_unaer_neun_grundzustaende():
    s = _settings(C.PRESET_SCHLUPF)
    sl = EV.analyse_slack(s)
    assert sl["verdikt"][0] == "warning"
    assert [sl["vielf"][k]["g"] for k in ("binär", "begrenzt", "unär")] == [1, 1, 9] and sl["A"] == 3
    assert EV.analyse(s)["p"] == sl["p"]  # dieselbe Instanz in Experiment 1 und 3


def test_schlupf_zufallsinstanz_alle_a_faktoren_laufen_durch():
    for f in C.SLACK_A_FAKTOREN:
        for anteil in C.SLACK_ANTEILE:
            sl = EV.analyse_slack(EV.Settings(slack_quelle=C.SLACK_QUELLEN[1], slack_anteil=anteil, slack_a_faktor=f))
            assert sl["verdikt"][0] in ("success", "warning", "info")


def _such(problem, spec_a, spec_b, algo, var):
    d = D.suche(problem)
    a, b = D.such_zeile(d, spec_a, algo, var), D.such_zeile(d, spec_b, algo, var)
    return EV.code_search(a["p"], a["se"], b["p"], b["se"])


def test_suchkosten_unabhaengige_menge():
    s = _settings(C.PRESET_SUCHE_MIS)
    assert s.such_problem == C.SUCH_PROBLEME[0] and s.a_faktor == "20"
    n = C.SUCH_PROBLEME[0]
    assert _such(n, "f=1.5", "f=20", "sa", "fest") == "faellt"
    assert _such(n, "f=1.5", "f=20", "tabu", "fest") == "faellt"
    assert _such(n, "f=1.5", "f=20", "sa", "abgestimmt") in ("kein_unterschied", "klein_faellt")
    d = D.suche(n)
    f, a = D.such_zeile(d, "f=20", "sa", "fest"), D.such_zeile(d, "f=20", "sa", "abgestimmt")
    assert EV.verdict_abstimmung("A", f["p"], f["se"], a["p"], a["se"], "20")[0] == "success" and EV.code_search(f["p"], f["se"], a["p"], a["se"], loesbar=0.0) == "steigt"


def test_suchkosten_bisektion():
    s = _settings(C.PRESET_SUCHE_BIS)
    assert s.such_problem == C.SUCH_PROBLEME[1] and s.problem == C.BIS
    n = C.SUCH_PROBLEME[1]
    assert _such(n, "f=1.5", "f=20", "sa", "abgestimmt") == "faellt" and _such(n, "f=1.5", "f=20", "sa", "fest") == "faellt"
    assert _such(n, "f=1.5", "f=20", "tabu", "fest") == "kein_unterschied"
    d = D.suche(n)
    f, a = D.such_zeile(d, "f=20", "sa", "fest"), D.such_zeile(d, "f=20", "sa", "abgestimmt")
    assert EV.code_search(f["p"], f["se"], a["p"], a["se"], loesbar=0.0) == "kein_unterschied"


def test_suchkosten_rucksack_ist_nicht_auswertbar():
    n = C.SUCH_PROBLEME[2]
    for algo, var in (("sa", "abgestimmt"), ("sa", "fest"), ("tabu", "fest")):
        assert _such(n, "f=1.5", "f=20", algo, var) == "nicht_auswertbar"


def test_rauschen_menge_hat_ein_fenster_und_bisektion_wird_vom_rauschen_dominiert():
    s = _settings(C.PRESET_RAUSCH_MIS)
    zn = D.noise_zeilen(s.noise_problem, s.noise_modell, s.noise_sigma)
    code, wirkung, _ = EV.code_noise(zn)
    assert (code, wirkung) == ("fenster", "schadet_deutlich") and EV.verdict_noise(zn)[0] == "success"
    s = _settings(C.PRESET_RAUSCH_BIS)
    zn = D.noise_zeilen(s.noise_problem, s.noise_modell, s.noise_sigma)
    assert EV.code_noise(zn)[0] == "rauschen_dominiert" and EV.verdict_noise(zn)[0] == "error"


def test_jede_voreinstellung_hat_eine_pruefung_oben():
    """Jede Voreinstellung ist von mindestens einem der Titel-Tests oben abgedeckt: die Namen stehen hier, damit eine neue Voreinstellung nicht ohne Test bleibt."""
    geprueft = {C.PRESET_STANDARD, C.PRESET_PFAD_UNTER, C.PRESET_PFAD_GLEICH, C.PRESET_PFAD_GUT, C.PRESET_KANTE, C.PRESET_GETRENNT, C.PRESET_MENGE_U, C.PRESET_BISEKTION,
                C.PRESET_EINHEIT, C.PRESET_SCHLUPF, C.PRESET_SUCHE_MIS, C.PRESET_SUCHE_BIS, C.PRESET_RAUSCH_MIS, C.PRESET_RAUSCH_BIS}
    assert geprueft == set(C.PRESETS)


# --------------------------------------------------------------------------------------------- Regler, Permalink
def test_sichtbare_regler_je_problem():
    gem = {"problem", "a_faktor", "slack_quelle", "slack_a_faktor", "such_problem", "noise_problem", "noise_modell", "noise_sigma"}
    assert P.sichtbar(C.MIS_G, C.SLACK_QUELLEN[0]) == gem | {"n_mis", "grad", "seed"}
    assert P.sichtbar(C.BIS, C.SLACK_QUELLEN[0]) == gem | {"n_bis", "grad", "seed"}
    assert P.sichtbar(C.KNAP, C.SLACK_QUELLEN[0]) == gem | {"n_knap", "einheit", "seed"}
    for h in C.HAND_NAMEN:
        assert P.sichtbar(h, C.SLACK_QUELLEN[0]) == gem
    assert P.sichtbar(C.MIS_U, C.SLACK_QUELLEN[1]) == gem | {"n_mis", "grad", "seed", "slack_anteil", "slack_seed"}


def test_permalink_wert_wird_begrenzt_und_ungueltiges_verworfen():
    assert P.begrenzen("n_mis", "999") == C.N_MIS_MAX and P.begrenzen("n_mis", "-3") == C.N_MIS_MIN
    assert P.begrenzen("n_bis", "13") == 12 and P.begrenzen("n_bis", "7") == 6
    assert P.begrenzen("seed", "abc") is None and P.begrenzen("seed", "5") == 5
    assert P.begrenzen("problem", "gibt es nicht") is None and P.begrenzen("problem", C.BIS) == C.BIS
    assert P.begrenzen("a_faktor", "7/2") is None and P.begrenzen("a_faktor", "3/2") == "3/2"
    assert P.begrenzen("einheit", "9") == C.EINHEIT_MAX


def test_a_faktoren_sind_exakte_brueche():
    for f in C.A_FAKTOREN + C.SLACK_A_FAKTOREN:
        assert Fr(f) >= 0
    assert T.astar_anzeige(Fr(-2)) == 0
