"""Erzeugt die eingefrorenen Messdaten `daten/qsg_*.json` (Teile: faust, skala, entartung, rauschen) und prüft sie: `--check` rechnet neu und vergleicht.

VORAB FESTGELEGT (vor dem ersten Lauf geschrieben, 2026-12-13). Alle Instanzen erfunden, Zufall nur über SplitMix64 (qsg_rng), Mess-Seeds ab 100000.
Mit den Werkzeugen der Planung wurde nur vorgemessen; hier wird mit den Modulen der Demo NEU gemessen, und Abweichungen zum Plan stehen in der README.

faust    Anteil ok(R) der Faustregeln R = S, 1,5 S, 2 S, Spanne auf vier Problemen: ungewichtete und gewichtete (1..10) unabhängige Menge (n = 14, 18; mittlerer Grad 2, 4; je 60 Instanzen),
         Bisektion (n = 14, 18; Grad 3, 6; je 60), Rucksack (Gewichte 1..15, Werte 1..20, C = floor(Summe w / 2); n = 14, 30; je 100; A* per DP).
         Prüfungen: A* <= A_th je Instanz (Satz); an den ersten 3 Instanzen jeder Zelle: Grundzustände aus der Aufzählung bei A*, knapp darüber, knapp darunter
         und an den Regelwerten gegen den Satz; opt gegen scipy.optimize.milp (mip_rel_gap = 0); Rucksack n = 14: DP gegen Aufzählung.
         Stückurteil (wie im Plan): „die Faustregel verhält sich je Problem verschieden“, wenn für R = S zwei gepoolte Probleme sich im Anteil ok um mindestens 0,30
         unterscheiden ODER im Median-Überschuss R ÷ A* um mindestens den Faktor 3; sonst wäre das Stück ein Reiter.
skala    Einheit der Gewichte beim Rucksack (n = 8, Werte 1..10, Budgetanteil 0,5, 2000 Instanzen je Zelle): Gewichte und Budget mit k multipliziert. Prüfung: A*(k) = A*(1) ÷ k² in jeder
         Instanz (exakte Brüche, DP je skalierter Instanz); ok(¼ v_max) je k und für Gewichte 1..15. Urteil vorab: „die Einheit erklärt die Wirkung des Gewichtsbereichs“, wenn ok(k = 4) >= ok(1..15) - 0,05;
         „erklärt teilweise“, wenn ok(k = 2) - ok(k = 1) >= 0,15, aber ok(k = 4) < ok(1..15) - 0,05; sonst „erklärt nicht“.
entartung Anteil der Zufallsinstanzen (n = 8, Gewichte 1..4, Werte 1..10, Budgetanteil 0,3 / 0,5 / 0,7, je 20000), bei denen die Schlupfkodierung (binär, begrenzt, unär) mehr Grundzustände als
         optimale Auswahlen hat (A = 2 v_max > A*). Prüfung: Formel gegen die volle (x, y)-Aufzählung (unär, C <= 5, 30 Instanzen). Abweichung zum Planwert (0,171 / 0,254 / 0,366),
         wenn |p - Planwert| > 3 kombinierte Standardfehler.
rauschen n = 14, je 100 Instanzen (gewichtete Menge G(n; 0,25), Bisektion G(n; 0,3)), F = A ÷ S im Faktor-2-Gitter 1/16..32, 10 Ziehungen, σ = 0,01 und 0,03 (Annahmen),
         beide Programmierarten (QUBO, Ising). Prüfung: QUBO = f + A·pen in allen Zuständen (3 Instanzen), Ising = QUBO bis auf eine Konstante, Treffer-Schleife gegen Definition.
         Erwartung vorab (nur σ = 0,03, Pegel σ·c_max; Abweichung steht in der README): gewichtete Menge/QUBO Fenster, großes F schadet deutlich; gewichtete Menge/Ising kein Fenster, schadet deutlich;
         Bisektion/QUBO Rauschen dominiert; Bisektion/Ising kein Fenster, schadet deutlich.

rauschen_s Gegenprobe zu `rauschen` (Ergänzung nach der unabhängigen Aussagenprüfung, 2026-12-14): dieselben Instanzen, Seeds und Ziehungen, aber der Rauschpegel ist fest σ·S
         (S = Skala der Zielfunktion, unabhängig von A) statt σ·c_max (c_max wächst mit A). Erwartung vorab: der Treffer fällt bei großem F nicht mehr.

Aufruf: <PY> -X utf8 -B tools/qsg_make_tables.py <faust|skala|entartung|rauschen|rauschen_s|alle> [--check] < /dev/null
Ausgabe: daten/qsg_<teil>.json; am Ende `GESAMT: <n> Prüfungen, <m> Fehler`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))

import qsg_constants as C  # noqa: E402
import qsg_noise as N  # noqa: E402
import qsg_probleme as P  # noqa: E402
import qsg_rules as R  # noqa: E402
import qsg_slack as SL  # noqa: E402
import qsg_threshold as T  # noqa: E402

DATEN = os.path.join(os.path.dirname(HIER), "daten")
S0 = C.MESS_SEED0
PRUEF = {"n": 0, "fehler": 0, "meldungen": []}


def pruefe(ok, text):
    PRUEF["n"] += 1
    if not ok:
        PRUEF["fehler"] += 1
        if len(PRUEF["meldungen"]) < 40:
            PRUEF["meldungen"].append(text)


def bruch(x):
    return None if x is None else f"{x.numerator}/{x.denominator}"


def milp_opt(p: P.Problem) -> int:
    """Zweites Verfahren für opt (unabhängige Menge, Bisektion): scipy.optimize.milp (HiGHS), mip_rel_gap = 0. Rückgabe wie f (kleinster Wert)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = p.n
    if p.kind == "mis":
        rows = []
        for i, j in p.edges:
            r = np.zeros(n)
            r[i] = r[j] = 1
            rows.append(r)
        res = milp(-np.array(p.w, float), constraints=LinearConstraint(np.array(rows), -np.inf, 1), integrality=np.ones(n), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
        return int(round(res.fun))
    m = len(p.edges)
    rows, lo, hi = [], [], []
    for e, (i, j) in enumerate(p.edges):
        for a, b in ((1, -1), (-1, 1)):
            r = np.zeros(n + m)
            r[n + e], r[i], r[j] = 1, -a, -b
            rows.append(r), lo.append(0), hi.append(np.inf)
    r = np.zeros(n + m)
    r[:n] = 1
    rows.append(r), lo.append(n // 2), hi.append(n // 2)
    res = milp(np.concatenate([np.zeros(n), np.ones(m)]), constraints=LinearConstraint(np.array(rows), lo, hi),
               integrality=np.concatenate([np.ones(n), np.zeros(m)]), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    return int(round(res.fun))


# ------------------------------------------------------------------------------------------------------------------ faust
ZELLEN = [
    ("MIS ungewichtet", "mis", False, (14, 18), (2, 4), 60),
    ("MIS gewichtet 1..10", "mis", True, (14, 18), (2, 4), 60),
    ("Bisektion", "bis", False, (14, 18), (3, 6), 60),
    ("Rucksack w 1..15, v 1..20", "knap", False, (14, 30), (0,), 100),
]


def teil_faust() -> dict:
    out = {"zellen": [], "pool": {}}
    for label, kind, gew, ns, grade, K in ZELLEN:
        pool_zeilen = []
        for n in ns:
            for d in grade:
                zeilen = R.zelle(kind, n, d if d else 3.0, gew, range(S0, S0 + K))
                for z, s in zip(zeilen, range(S0, S0 + K)):
                    pruefe(z["a_th"] is None or z["a_roh"] is None or z["a_roh"] <= z["a_th"], f"A* > A_th {label} n={n} d={d} seed={s}")
                for s in range(S0, S0 + 3):  # Orakel an den ersten Instanzen
                    p = P.make_problem(kind, n, d if d else 3.0, s, gew)
                    a = T.analyse(p)
                    if kind != "knap":
                        pruefe(a["opt"] == milp_opt(p), f"opt gegen milp {label} n={n} d={d} s={s}")
                    if kind != "knap" and n <= 18 and a["a_roh"] is not None:
                        ar = a["a_roh"]
                        if ar > 0:
                            g = P.grundzustaende(p, ar)
                            pruefe(g["unzulaessig"] >= 1 and g["anzahl"] > g["unzulaessig"], f"Gleichstand bei A* {label} n={n} s={s}")
                            pruefe(P.grundzustaende(p, ar + Fraction(1, 1000))["unzulaessig"] == 0, f"knapp über A* {label} n={n} s={s}")
                            pruefe(P.grundzustaende(p, ar - Fraction(1, 1000))["anzahl"] == P.grundzustaende(p, ar - Fraction(1, 1000))["unzulaessig"], f"knapp unter A* {label} n={n} s={s}")
                        for r, w in R.regelwerte(p).items():
                            g = P.grundzustaende(p, w)
                            pruefe((g["unzulaessig"] == 0) == (w > ar), f"Regelwert {r} {label} n={n} s={s}")
                if kind == "knap" and n == 14:
                    for s in range(S0, S0 + K):
                        p = P.make_problem(kind, n, 3.0, s)
                        pruefe(T.stufen_dp(p) == T.stufen_aufzaehlung(p), f"Rucksack DP gegen Aufzählung s={s}")
                st = R.statistik(zeilen)
                out["zellen"].append({"problem": label, "n": n, "grad": d, "instanzen": K, "statistik": st,
                                      "zeilen": [{"seed": z["seed"], "a_roh": bruch(z["a_roh"]), "S": z["S"], "spanne": z["spanne"], "a_th": z["a_th"]} for z in zeilen]})
                pool_zeilen += zeilen
        st = R.statistik(pool_zeilen)
        out["pool"][label] = st
    oks = [v["ok"]["A = S"] for v in out["pool"].values()]
    meds = [v["ueberschuss"]["A = S"] for v in out["pool"].values()]
    out["entscheidung"] = {"unterschied_ok": max(oks) - min(oks), "verhaeltnis_ueberschuss": max(meds) / min(meds)}
    out["entscheidung"]["verschieden"] = out["entscheidung"]["unterschied_ok"] >= 0.30 or out["entscheidung"]["verhaeltnis_ueberschuss"] >= 3
    return out


# ------------------------------------------------------------------------------------------------------------------ skala
def teil_skala() -> dict:
    NI = 2000
    out = {"je_k": {}, "instanzen": NI}
    for k in (1, 2, 3, 4):
        ok, med = 0, []
        for s in range(S0, S0 + NI):
            a1 = T.analyse(SL.make_klein(0.5, s))["a_roh"]
            pk = SL.make_klein(0.5, s, einheit=k)
            ak = T.analyse(pk)["a_roh"]
            pruefe(ak == a1 / (k * k), f"A*(k) = A*(1)/k^2 k={k} s={s}")
            ok += Fraction(pk.skala(), 4) > ak
            med.append(float(ak) / pk.skala())
        out["je_k"][str(k)] = {"ok_viertel_vmax": ok / NI, "median_astern_durch_vmax": float(np.median(med))}
    ok15, med15 = 0, []
    for s in range(S0, S0 + NI):
        p = SL.make_klein(0.5, s, wmax=15)
        a = T.analyse(p)["a_roh"]
        ok15 += Fraction(p.skala(), 4) > a
        med15.append(float(a) / p.skala())
    out["gewichte_1_15"] = {"ok_viertel_vmax": ok15 / NI, "median_astern_durch_vmax": float(np.median(med15))}
    k1, k2, k4 = (out["je_k"][x]["ok_viertel_vmax"] for x in ("1", "2", "4"))
    g = out["gewichte_1_15"]["ok_viertel_vmax"]
    out["urteil"] = "erklaert" if k4 >= g - 0.05 else ("teilweise" if k2 - k1 >= 0.15 else "nicht")
    return out


# ------------------------------------------------------------------------------------------------------------------ entartung
def teil_entartung() -> dict:
    NI = 20000
    out = {"instanzen": NI, "anteile": {}}
    plan = {"0.3": 0.171, "0.5": 0.254, "0.7": 0.366}
    for anteil in (0.3, 0.5, 0.7):
        mehr = {k: 0 for k in SL.KODIERUNGEN}
        mehr_als_eine = 0
        for s in range(S0, S0 + NI):
            p = SL.make_klein(anteil, s)
            v = SL.vielfachheit_alle(p)
            for k in SL.KODIERUNGEN:
                mehr[k] += v[k]["g"] > v[k]["n_opt"]
            mehr_als_eine += v["unär"]["n_opt"] > 1
        e = {k: {"anteil": mehr[k] / NI, "se": math.sqrt(mehr[k] / NI * (1 - mehr[k] / NI) / NI)} for k in SL.KODIERUNGEN}
        e["unär_mehr_als_eine_optimale_auswahl"] = mehr_als_eine / NI
        p_, se_ = e["unär"]["anteil"], e["unär"]["se"]
        e["abweichung_zum_plan_in_se"] = abs(p_ - plan[str(anteil)]) / math.hypot(se_, 0.003)
        out["anteile"][str(anteil)] = e
    # Formel gegen volle (x, y)-Aufzählung (unär)
    gepr, s = 0, 0
    while gepr < 30 and s < 20000:
        p = SL.make_klein(0.3, 200000 + s)
        s += 1
        if p.C > 5:
            continue
        for kod in ("unär", "begrenzt", "binär"):
            pruefe(SL.vielfachheit(p, kod)["g"] == _g_voll(p, kod), f"g Formel gegen Aufzählung s={s} {kod}")
        gepr += 1
    out["formelpruefung_instanzen"] = gepr
    return out


def _g_voll(p: P.Problem, kod: str) -> int:
    """Zahl der Grundzustände aus der vollen (x, y)-Aufzählung bei A = 2 v_max (alles aus der Definition)."""
    co = P.schlupf_koeffizienten(p.C, kod)
    A = 2 * max(p.v)
    best, cnt = None, 0
    for z in range(1 << (p.n + len(co))):
        x = [(z >> i) & 1 for i in range(p.n)]
        y = [(z >> (p.n + i)) & 1 for i in range(len(co))]
        Wt = sum(p.w[i] * x[i] for i in range(p.n)) + sum(c * b for c, b in zip(co, y))
        e = -sum(p.v[i] * x[i] for i in range(p.n)) + A * (Wt - p.C) ** 2
        if best is None or e < best:
            best, cnt = e, 1
        elif e == best:
            cnt += 1
    return cnt


# ------------------------------------------------------------------------------------------------------------------ rauschen
def teil_rauschen(norm: str = "cmax") -> dict:
    """norm "cmax": σ relativ zum größten programmierten Betrag (Messung der Demo); "S": fester Pegel σ·S (Gegenprobe, Teil `rauschen_s`; sonst identisch, gleiche Instanzen und Ziehungen)."""
    out = {}
    for kind, label in (("mis", "gewichtete Menge"), ("bis", "Bisektion")):
        zeilen, rohe = [], []
        for k in range(100):
            p = N.instanz_noise(kind, k)
            if k < 3:  # Orakel
                _noise_orakel(p, kind, k)
            r = N.messe_instanz(p, N.F_GITTER, N.SIGMAS, mix_seed_noise(kind, k), norm=norm)
            rohe.append(r)
        agg = N.aggregiere(rohe)
        out[kind] = {"label": label, "instanzen": 100, "ziehungen": 10, **({"norm": norm} if norm != "cmax" else {}),
                     "zeilen": {m: [{"F": str(F), "ok_sauber": agg[m][F][0], **{f"t{sg}": agg[m][F][1][sg][0] for sg in N.SIGMAS}, **{f"se{sg}": agg[m][F][1][sg][1] for sg in N.SIGMAS}}
                                    for F in N.F_GITTER] for m in N.MODELLE},
                     "je_instanz": [{m: {str(F): {"sauber": r[m][F]["sauber"], **{str(sg): r[m][F][sg] for sg in N.SIGMAS}} for F in N.F_GITTER} for m in N.MODELLE} for r in rohe[:5]]}
    return out


def mix_seed_noise(kind: str, k: int) -> int:
    from qsg_rng import mix_seed

    return mix_seed(S0 + 7, 1 if kind == "mis" else 2, k)


def _noise_orakel(p: P.Problem, kind: str, k: int):
    from qsg_rng import SplitMix64

    f, pen = P.alle_f_pen(p)
    S = Fraction(p.skala())
    A = 2 * S
    lin, quad, c0 = P.qubo(p, A)
    h, J, cc = N.qubo_zu_ising(lin, quad, c0)
    rng = SplitMix64(S0 + k)
    for _ in range(40):
        z = rng.below(1 << p.n)
        x = [(z >> i) & 1 for i in range(p.n)]
        fd, pd = P.f_pen(p, x)
        pruefe((fd, pd) == (int(f[z]), int(pen[z])), f"direkt gegen Feld {kind} k={k}")
        pruefe(P.qubo_energie(lin, quad, c0, x) == fd + A * pd, f"QUBO gegen f + A pen {kind} k={k}")
        s = [2 * v - 1 for v in x]
        ei = cc + sum(h[i] * s[i] for i in range(p.n)) + sum(v * s[i] * s[j] for (i, j), v in J.items())
        pruefe(ei == fd + A * pd, f"Ising gegen QUBO {kind} k={k}")


# ------------------------------------------------------------------------------------------------------------------ Steuerung
TEILE = {"faust": teil_faust, "skala": teil_skala, "entartung": teil_entartung, "rauschen": teil_rauschen, "rauschen_s": lambda: teil_rauschen("S")}


def vergleiche(a, b, pfad="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{pfad}: Schlüssel verschieden"]
        return [m for k in a for m in vergleiche(a[k], b[k], f"{pfad}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in vergleiche(x, y, f"{pfad}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        return [] if (a is not None and b is not None and abs(a - b) <= 1e-9) else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def main(argv):
    check = "--check" in argv
    namen = [a for a in argv if not a.startswith("--")]
    if not namen:
        print(__doc__)
        return 2
    if namen == ["alle"]:
        namen = list(TEILE)
    os.makedirs(DATEN, exist_ok=True)
    for name in namen:
        t0 = time.time()
        daten = json.loads(json.dumps(TEILE[name](), sort_keys=True))
        pfad = os.path.join(DATEN, f"qsg_{name}.json")
        if check:
            alt = json.load(open(pfad, encoding="utf-8"))
            diff = vergleiche(daten, alt)
            pruefe(not diff, f"{name}: {len(diff)} Abweichungen zur eingefrorenen Datei, z. B. {diff[:3]}")
            print(f"{name}: {'gleich' if not diff else 'ABWEICHUNG'} ({time.time() - t0:.0f} s)")
        else:
            with open(pfad, "w", encoding="utf-8") as f:
                json.dump(daten, f, ensure_ascii=False, sort_keys=True, indent=1)
            print(f"{name}: geschrieben {pfad} ({time.time() - t0:.0f} s)")
    for m in PRUEF["meldungen"]:
        print("FEHLER:", m)
    print(f"GESAMT: {PRUEF['n']} Prüfungen, {PRUEF['fehler']} Fehler")
    return 1 if PRUEF["fehler"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
