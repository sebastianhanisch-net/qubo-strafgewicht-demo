"""Aussagen: jede Zahl der README und der App kommt aus den eingefrorenen Messdaten; die Daten selbst werden an Stichproben aus den Erzeugern nachgerechnet.

Die vollständige Neuberechnung (alle Tabellen, mehrere Minuten) macht `tools/qsg_make_tables.py ... --check` und `tools/qsg_make_suche.py ... --check`; hier laufen Stichproben und
die Selbstkonsistenz der Dateien. Neu gerechnete Gleitkommazahlen werden als Band verglichen (Linux und Windows rechnen BLAS-Summen verschieden)."""

import importlib.util
import json
import math
import re
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import qsg_constants as C
import qsg_daten as D
import qsg_noise as N
import qsg_probleme as P
import qsg_rules as R
import qsg_slack as SL
import qsg_texte as TX
import qsg_threshold as T
from qsg_rng import mix_seed

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _werkzeug(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclass mit `from __future__ import annotations` sucht sein Modul
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------------------------------- README und App
def test_readme_enthaelt_kernbotschaft_und_gegenlage_woertlich():
    assert TX.kernbotschaft() in README
    assert TX.gegenlage() in README


def test_app_zeigt_dieselbe_kernbotschaft_und_gegenlage():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    texte = [m.value for m in at.markdown]
    assert TX.kernbotschaft() in texte and TX.gegenlage() in texte


def test_readme_befundetabelle_enthaelt_jede_zahl_aus_den_daten():
    fehlt = [a for a, z, q in TX.zahlen() if f"| {a} | {z} | `{q}` |" not in README]
    assert not fehlt, fehlt


def test_readme_nennt_nur_vorhandene_dateien():
    for datei in re.findall(r"`(daten/qsg_[a-z_]+\.json)`", README):
        assert (ROOT / datei).exists(), datei
    for datei in re.findall(r"`((?:tools/)?qsg_[a-z_]+\.py)`", README):
        assert (ROOT / datei).exists(), datei


def test_readme_angaben_zu_standardfehlern_abweichungen_und_entscheidung():
    suche = [D.lade(f"suche_{k}") for k in ("mis", "bisect", "knap")]
    se_max = max(z["se"] for d in suche for z in d["zeilen"])
    assert f"bis {TX.d2(se_max)};" in README or f"bis {TX.d2(se_max)}:" in README
    en = D.entartung()
    for anteil, plan in (("0.3", "0,57"), ("0.5", "0,38"), ("0.7", "1,75")):
        assert TX.d2(en["anteile"][anteil]["abweichung_zum_plan_in_se"]) == plan
    ent = D.faust()["entscheidung"]
    assert TX.d2(ent["unterschied_ok"]) == "0,84" and TX.d1(ent["verhaeltnis_ueberschuss"]) == "26,7" and ent["verschieden"]
    assert "Abweichung 0,57 / 0,38 / 1,75 Standardfehler" in README


# ----------------------------------------------------------------------------------------------------------------------- Selbstkonsistenz
def _zeilen(zellen):
    return [{"seed": z["seed"], "a_roh": None if z["a_roh"] is None else Fr(z["a_roh"]), "S": z["S"], "spanne": z["spanne"], "a_th": z["a_th"]} for z in zellen]


def _gleich(a, b, pfad=""):
    if isinstance(a, dict):
        assert set(a) == set(b), pfad
        for k in a:
            _gleich(a[k], b[k], f"{pfad}/{k}")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-9), pfad
    else:
        assert a == b, pfad


def test_faust_statistik_der_zellen_und_pools_folgt_aus_den_instanzzeilen():
    fa = D.faust()
    je_problem = {}
    for zelle in fa["zellen"]:
        zeilen = _zeilen(zelle["zeilen"])
        assert len(zeilen) == zelle["instanzen"]
        _gleich(json.loads(json.dumps(R.statistik(zeilen))), zelle["statistik"], zelle["problem"])
        je_problem.setdefault(zelle["problem"], []).extend(zeilen)
    assert set(je_problem) == set(fa["pool"])
    for name, zeilen in je_problem.items():
        _gleich(json.loads(json.dumps(R.statistik(zeilen))), fa["pool"][name], name)


def test_faust_stichprobe_aus_dem_erzeuger_nachgerechnet():
    fa = D.faust()
    arten = {"MIS ungewichtet": ("mis", False), "MIS gewichtet 1..10": ("mis", True), "Bisektion": ("bis", True), "Rucksack w 1..15, v 1..20": ("knap", True)}
    gesehen = set()
    for zelle in fa["zellen"]:
        if zelle["problem"] in gesehen:
            continue
        gesehen.add(zelle["problem"])
        kind, gew = arten[zelle["problem"]]
        seeds = [z["seed"] for z in zelle["zeilen"][:4]]
        neu = R.zelle(kind, zelle["n"], zelle["grad"] if zelle["grad"] else 3.0, gew, seeds)
        for z_neu, z_alt in zip(neu, zelle["zeilen"]):
            assert z_neu["a_roh"] == (None if z_alt["a_roh"] is None else Fr(z_alt["a_roh"])) and z_neu["S"] == z_alt["S"] and z_neu["spanne"] == z_alt["spanne"]
    assert gesehen == set(arten)


def test_skala_ganz_nachgerechnet():
    mod = _werkzeug("qsg_make_tables")
    neu = json.loads(json.dumps(mod.teil_skala(), sort_keys=True))
    assert mod.vergleiche(neu, D.skala()) == []
    assert mod.PRUEF["fehler"] == 0 and neu["urteil"] == "erklaert"


def test_entartung_stichprobe_innerhalb_des_standardfehlers():
    en = D.entartung()
    N_TEIL = 1500
    for anteil in ("0.3", "0.5", "0.7"):
        mehr = {k: 0 for k in SL.KODIERUNGEN}
        for s in range(C.MESS_SEED0, C.MESS_SEED0 + N_TEIL):
            v = SL.vielfachheit_alle(SL.make_klein(float(anteil), s))
            for k in SL.KODIERUNGEN:
                mehr[k] += v[k]["g"] > v[k]["n_opt"]
        for k in SL.KODIERUNGEN:
            p = en["anteile"][anteil][k]["anteil"]
            assert abs(mehr[k] / N_TEIL - p) <= 4 * math.sqrt(max(p * (1 - p), 0.0005) / N_TEIL), (anteil, k)


def test_rauschen_stichprobe_innerhalb_eines_bandes_nachgerechnet():
    mod = _werkzeug("qsg_make_tables")
    d = D.lade("rauschen")
    for kind in ("mis", "bis"):
        for k in range(2):
            r = N.messe_instanz(N.instanz_noise(kind, k), N.F_GITTER, N.SIGMAS, mod.mix_seed_noise(kind, k))
            for m in N.MODELLE:
                for F in N.F_GITTER:
                    alt = d[kind]["je_instanz"][k][m][str(F)]
                    assert r[m][F]["sauber"] == alt["sauber"]
                    for sg in N.SIGMAS:
                        assert abs(r[m][F][sg] - alt[str(sg)]) <= 0.1 + 1e-9, (kind, k, m, F, sg)


def test_rauschen_aggregat_folgt_aus_den_gespeicherten_instanzen_nur_fuer_ok_sauber_in_0_bis_1():
    for kind, v in D.lade("rauschen").items():
        assert v["instanzen"] == 100 and v["ziehungen"] == 10
        for m, zeilen in v["zeilen"].items():
            assert [z["F"] for z in zeilen] == [str(F) for F in N.F_GITTER]
            for z in zeilen:
                assert 0 <= z["ok_sauber"] <= 1 and 0 <= z["t0.03"] <= 1 and z["se0.03"] >= 0


@pytest.mark.parametrize("kind", ["mis", "bisect", "knap"])
def test_suchdateien_mittel_standardfehler_und_verdikte_folgen_aus_den_je_instanz_zahlen(kind):
    d = D.lade(f"suche_{kind}")
    assert d["instanzen"] == 12 and d["laeufe"] == 40 and d["abstimm_instanzen"] == 5 and d["abstimm_laeufe"] == 12
    assert d["seeds_mess"][0] >= C.MESS_SEED0 and d["seeds_abstimm"][0] >= C.TUNE_SEED0 and d["seeds_abstimm"][1] < C.MESS_SEED0
    for z in d["zeilen"]:
        je = np.array(z["je_instanz"])
        assert len(je) == 12 and z["p"] == pytest.approx(je.mean()) and z["se"] == pytest.approx(je.std(ddof=1) / math.sqrt(12))
        assert 0 <= z["p"] <= 1
    from qsg_evaluation import code_search

    for algo in ("sa", "tabu"):
        for var in ("abgestimmt", "fest", "Standard"):
            a, b = D.such_zeile(d, "f=1.5", algo, var), D.such_zeile(d, "f=20", algo, var)
            assert d["verdikte"][f"{algo}/{var}"]["1.5->20"] == code_search(a["p"], a["se"], b["p"], b["se"])


@pytest.mark.parametrize("kind", ["mis", "bisect", "knap"])
def test_suchdateien_wahrheit_stichprobe_nachgerechnet(kind):
    mod = _werkzeug("qsg_make_suche")
    d = D.lade(f"suche_{kind}")
    ev = mod.instanzen(kind, C.MESS_SEED0, 12)
    for q in (0, 5):
        if kind == "bisect" and q == 5:
            continue  # n = 24: 2^24 Zustände je Instanz, eine genügt
        wh = mod.wahrheit(kind, ev[q])
        assert wh["opt"] == d["opt"][q]
        assert str(wh["a_roh"]) == d["a_roh"][q] or Fr(d["a_roh"][q]) == wh["a_roh"]
    assert mod.PRUEF["fehler"] == 0


def test_seeds_der_messungen_sind_von_den_abstimmseeds_getrennt():
    assert C.TUNE_SEED0 < C.MESS_SEED0
    assert mix_seed(C.MESS_SEED0, 1) != mix_seed(C.TUNE_SEED0, 1)


def test_hinreichende_schranke_und_satz_an_den_faust_instanzen_stichprobe():
    """Der Satz und die Schranke A* <= A_th (aus der Messung) an den ersten Instanzen jeder Zelle noch einmal aus der Definition."""
    for zelle in D.faust()["zellen"][:4]:
        for z in zelle["zeilen"][:2]:
            if z["a_th"] is not None and z["a_roh"] is not None:
                assert Fr(z["a_roh"]) <= z["a_th"]
    p = P.make_problem("mis", 10, 3, C.MESS_SEED0, True)
    a = T.analyse(p)["a_roh"]
    assert P.grundzustaende(p, a + Fr(1, 1000))["unzulaessig"] == 0 and P.grundzustaende(p, a)["unzulaessig"] >= 1


# ----------------------------------------------------------------------------------------------------------------------- A*roh <= S (Reparaturargument)
def _reparatur(p, x):
    """Aus einem unzulässigen Zustand x einen zulässigen x' machen (das Reparaturargument der README): Rückgabe (x', Zahl der Schritte m)."""
    x, m = list(x), 0
    if p.kind == "mis":
        for i, j in p.edges:  # je verletzter Kante einen Endknoten entfernen
            if x[i] and x[j]:
                x[i], m = 0, m + 1
    elif p.kind == "bis":
        d = sum(x) - p.n // 2  # |d| Knoten in die andere Hälfte umlegen
        ziel, quelle = (0, 1) if d > 0 else (1, 0)
        for i in range(p.n):
            if m < abs(d) and x[i] == quelle:
                x[i], m = ziel, m + 1
    else:
        W = sum(p.w[i] * x[i] for i in range(p.n))  # Gegenstände entfernen, bis das Gewicht höchstens C beträgt
        for i in range(p.n):
            if W > p.C and x[i]:
                x[i], W, m = 0, W - p.w[i], m + 1
    return x, m


def _instanzen_reparatur():
    out = [(f"hand {name}", p) for name, p in P.HAND.items()]
    for s in range(8):
        out.append((f"mis ungewichtet {s}", P.make_problem("mis", 8, 2.5, 500 + s, gewichtet=False)))
        out.append((f"mis gewichtet {s}", P.make_problem("mis", 8, 3.0, 500 + s, gewichtet=True)))
        out.append((f"bis {s}", P.make_problem("bis", 8, 3.0, 500 + s)))
        out.append((f"knap {s}", P.make_problem("knap", 8, seed=500 + s)))
        out.append((f"knap Einheit 3 {s}", P.make_problem("knap", 8, seed=500 + s, einheit=3)))
    return out


def _skala_und_schrittkosten(p):
    """(S, größte Kosten je Reparaturschritt): mis w_max, bis größter Grad, knap v_max (die Schranke S nimmt bei der Bisektion max(Δ, 2))."""
    return p.skala(), {"mis": max(p.w) if p.kind == "mis" else 0, "bis": max(p.grade()) if p.kind == "bis" else 0, "knap": max(p.v) if p.kind == "knap" else 0}[p.kind]


@pytest.mark.parametrize("name,p", _instanzen_reparatur(), ids=[n for n, _ in _instanzen_reparatur()])
def test_astern_hoechstens_s_durch_reparaturargument_und_brute_force(name, p):
    """Für jeden unzulässigen Zustand (volle Aufzählung aus der Definition): die Reparatur liefert einen zulässigen Zustand mit m <= pen Schritten und Zusatzkosten <= Schrittkosten · m;
    daraus folgt (opt - f) / pen <= S. Dazu A*roh aus der Aufzählung gegen die Tabelle der Demo, und bei A = 1,5 S und 2 S sind alle Grundzustände zulässig und optimal."""
    S, kosten = _skala_und_schrittkosten(p)
    assert kosten <= S
    zustaende = [[(z >> i) & 1 for i in range(p.n)] for z in range(1 << p.n)]
    fp = [P.f_pen(p, x) for x in zustaende]
    opt = min(f for f, pen in fp if pen == 0)
    a_roh = None
    for x, (f, pen) in zip(zustaende, fp):
        if pen == 0:
            continue
        x2, m = _reparatur(p, x)
        f2, pen2 = P.f_pen(p, x2)
        assert pen2 == 0 and 1 <= m <= pen, (x, m, pen)
        assert f2 - f <= kosten * m, (x, f2 - f, kosten, m)
        assert opt <= f2
        q = Fr(opt - f, pen)
        assert q <= S
        a_roh = q if a_roh is None else max(a_roh, q)
    assert a_roh == T.analyse(p)["a_roh"]
    for faktor in (Fr(3, 2), Fr(2)):
        g = P.grundzustaende(p, faktor * S)
        assert g["unzulaessig"] == 0 and g["nicht_optimal"] == 0, (faktor, g)


def test_astern_gleich_s_kommt_vor_und_die_schranke_ist_dort_scharf():
    kante = P.HAND["Eine Kante, ungewichtet (Handbeispiel D)"]
    assert T.analyse(kante)["a_roh"] == kante.skala() == 1
    g = P.grundzustaende(kante, Fr(kante.skala()))
    assert g["unzulaessig"] >= 1  # A = S ist dort nur ein Gleichstand, 1,5 S genügt
    gleich = sum(T.analyse(P.make_problem("mis", 10, 3.0, 700 + s, gewichtet=False))["a_roh"] == 1 for s in range(12))
    assert gleich >= 1


def test_readme_sagt_garantie_nur_fuer_die_drei_aufgaben_und_nennt_das_reparaturargument():
    assert "eine Garantie ist das nicht" not in README and "Nicht „A = 2S garantiert“" not in README
    assert "Reparaturargument" in README and "A\\*roh ≤ S" in README
    assert "Für andere Aufgaben, Strafterme und Skalen folgt daraus nichts" in README


# ----------------------------------------------------------------------------------------------------------------------- Gegenproben (Aussagenprüfung)
def test_gegenprobe_fester_rauschpegel_daten_und_stichprobe():
    neu, alt = D.lade("rauschen_s"), D.lade("rauschen")
    mod = _werkzeug("qsg_make_tables")
    for kind in ("mis", "bis"):
        assert neu[kind]["norm"] == "S" and neu[kind]["instanzen"] == 100 and neu[kind]["ziehungen"] == 10
        for m in N.MODELLE:
            for z, z0 in zip(neu[kind]["zeilen"][m], alt[kind]["zeilen"][m]):
                assert z["F"] == z0["F"] and z["ok_sauber"] == z0["ok_sauber"]  # ohne Rauschen gleich: nur der Pegel ändert sich
            assert neu[kind]["zeilen"][m][-1]["F"] == "32"
    for kind in ("mis", "bis"):
        for k in range(2):
            r = N.messe_instanz(N.instanz_noise(kind, k), (Fr(32),), N.SIGMAS, mod.mix_seed_noise(kind, k), norm="S")
            for m in N.MODELLE:
                assert abs(r[m][Fr(32)][0.03] - neu[kind]["je_instanz"][k][m]["32"]["0.03"]) <= 0.1 + 1e-9, (kind, k, m)
    with pytest.raises(ValueError):
        N.messe_instanz(N.instanz_noise("mis", 0), (Fr(1),), N.SIGMAS, 1, norm="x")


def test_fester_pegel_der_treffer_faellt_nicht_mit_f_und_der_cmax_pegel_schon():
    k = TX.kennzahlen()
    assert all(s > 5 * c for s, c in zip(k["rausch_f32_s"], k["rausch_f32"]))
    for kind in ("mis", "bis"):
        for m in N.MODELLE:
            zeilen = D.lade("rauschen_s")[kind]["zeilen"][m]
            f_klein, f_gross = next(z for z in zeilen if z["F"] == "2"), zeilen[-1]
            assert f_gross["t0.03"] >= f_klein["t0.03"] - 2 * math.hypot(f_klein["se0.03"], f_gross["se0.03"])


def test_gegenprobe_absolute_temperatur_daten_und_neuberechnung():
    ab = D.suche_abs()
    for kind in ("mis", "bisect"):
        d, such = ab[kind], D.lade(f"suche_{kind}")
        fest = D.such_zeile(such, "f=20", "sa", "fest")
        assert d["cfg"] == fest["cfg"] and d["p_relativ"] == pytest.approx(fest["p"])  # derselbe Lauf wie in der Suchmessung
        je = np.array(d["je_instanz_absolut"])
        assert len(je) == d["instanzen"] == 12 and d["p_absolut"] == pytest.approx(je.mean()) and d["se_absolut"] == pytest.approx(je.std(ddof=1) / math.sqrt(12))
        assert d["u_verhaeltnis_median"] > 5  # die Skala u wächst mit A
    assert ab["mis"]["p_absolut"] > 100 * ab["mis"]["p_relativ"] and ab["bisect"]["p_absolut"] < 0.05
    mod = _werkzeug("qsg_make_abs")
    for kind in ("mis", "bisect"):
        neu = mod.messe(kind)
        assert abs(neu["p_absolut"] - ab[kind]["p_absolut"]) <= 0.1 and abs(neu["p_relativ"] - ab[kind]["p_relativ"]) <= 0.05
    assert mod.PRUEF["fehler"] == 0
