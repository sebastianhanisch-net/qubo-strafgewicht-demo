"""Annealing bei großem A mit ABSOLUTER Temperatur (Ergänzung zu Experiment 4): `daten/qsg_suche_abs.json`; `--check` rechnet neu und vergleicht.

Anlass (unabhängige Aussagenprüfung): In `qsg_anneal` ist die Temperatur Faktor × Skala u, und u (mittlere Zeilenbetragssumme von A plus |g|) wächst mit dem Strafgewicht A.
Das „feste“ Annealing der Suchmessung hält also die Faktoren fest, nicht die Temperaturen. Diese Ergänzung hält die TEMPERATUREN fest.

VORAB FESTGELEGT (vor dem ersten Lauf geschrieben, 2026-12-14). Dieselben Instanzen, Zufalls-Seeds, Läufe, Budgets und dieselbe feste Einstellung (bei A = 2 A* abgestimmt, aus
`daten/qsg_suche_<kind>.json`) wie in der Suchmessung, bei A = 20 A*. Einziger Unterschied: die Temperaturen sind Faktor × u(A bei 2 A*), also die absoluten Temperaturen der
festen Einstellung bei 2 A* (u wird je Instanz aus dem Ising-Modell bei 2 A* berechnet). Vehikel: gewichtete unabhängige Menge n = 40, Bisektion n = 24 (Rucksack nicht: dort ist
schon bei 1,5 A* nichts auswertbar). Erwartung vorab: unabhängige Menge deutlich über dem relativen Wert (Prüferin: 0,896), Bisektion bleibt bei etwa 0.
Prüfungen: der relative Lauf (Faktor × u(A bei 20 A*)) reproduziert den Wert der Suchmessung exakt.

Aufruf: <PY> -X utf8 -B tools/qsg_make_abs.py [--check] < /dev/null ; am Ende `GESAMT: <n> Prüfungen, <m> Fehler`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))

import qsg_anneal as AN  # noqa: E402
import qsg_constants as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("qsg_make_suche", os.path.join(HIER, "qsg_make_suche.py"))
MS = importlib.util.module_from_spec(_spec)
sys.modules["qsg_make_suche"] = MS
_spec.loader.exec_module(MS)

DATEN = os.path.join(os.path.dirname(HIER), "daten")
PRUEF = {"n": 0, "fehler": 0, "meldungen": []}
KINDS = ("mis", "bisect")
F_GROSS, F_REF = "20", "2"


def pruefe(ok, text):
    PRUEF["n"] += 1
    if not ok:
        PRUEF["fehler"] += 1
        if len(PRUEF["meldungen"]) < 40:
            PRUEF["meldungen"].append(text)


def messe(kind: str) -> dict:
    alt = json.load(open(os.path.join(DATEN, f"qsg_suche_{kind}.json"), encoding="utf-8"))
    ev = MS.instanzen(kind, C.MESS_SEED0, MS.K_EV)
    a_roh = [Fraction(a) for a in alt["a_roh"]]
    ref = [max(a, MS.ASTERN_BODEN) for a in a_roh]
    zeile = next(z for z in alt["zeilen"] if z["spec"] == f"f={F_GROSS}" and z["algo"] == "sa" and z["variante"] == "fest")
    cfg = tuple(zeile["cfg"])
    si = [s for s in MS.SPECS].index(("f", F_GROSS))
    tag = C.MESS_SEED0 + 100 * si + 0  # wie in qsg_make_suche.messe: tag_ev, Algorithmus sa = 0
    isg = [MS.zu_ising(p, Fraction(F_GROSS) * r) for p, r in zip(ev, ref)]
    isr = [MS.zu_ising(p, Fraction(F_REF) * r) for p, r in zip(ev, ref)]
    u_gross = np.array([AN.skala_u(i.A, i.g) for i in isg])
    u_ref = np.array([AN.skala_u(i.A, i.g) for i in isr])
    fref = np.array([4.0 * o for o in alt["opt"]])
    K, runs, c = len(ev), MS.RUNS_EV, MS.BUDGET_C
    A, g, const = AN.stack(isg)
    idx = np.repeat(np.arange(K), runs)
    seeds = [AN.seed_of(tag, 11, int(idx[r]), r % runs, c) for r in range(len(idx))]
    n = isg[0].n

    def lauf(u):
        sc = u[idx]
        res = AN.sa_batch(A, g, const, idx, seeds, int(c * n), cfg[0] * sc, cfg[1] * sc)
        return MS.erfolg_je_instanz(res["best"].reshape(K, runs), fref)

    je_rel = lauf(u_gross)
    je_abs = lauf(u_ref)
    pruefe(abs(float(je_rel.mean()) - zeile["p"]) < 1e-6, f"{kind}: relativer Lauf {je_rel.mean()} gegen Suchmessung {zeile['p']}")
    return {"kind": kind, "f": F_GROSS, "cfg": list(cfg), "instanzen": K, "laeufe": runs,
            "p_relativ": float(je_rel.mean()), "p_absolut": float(je_abs.mean()), "se_absolut": float(je_abs.std(ddof=1) / math.sqrt(K)),
            "je_instanz_absolut": [float(x) for x in je_abs],
            "u_verhaeltnis_median": float(np.median(u_gross / u_ref))}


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
        return [] if (a is not None and b is not None and abs(a - b) <= 1e-6) else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def main(argv):
    check = "--check" in argv
    t0 = time.time()
    out = {}
    for kind in KINDS:
        out[kind] = messe(kind)
        print(f"  {kind}: relativ {out[kind]['p_relativ']:.3f}, absolut {out[kind]['p_absolut']:.3f}, u-Verhältnis (Median) {out[kind]['u_verhaeltnis_median']:.2f} ({time.time() - t0:.0f} s)", flush=True)
    out = json.loads(json.dumps(out, sort_keys=True))
    pfad = os.path.join(DATEN, "qsg_suche_abs.json")
    if check:
        diff = vergleiche(out, json.load(open(pfad, encoding="utf-8")))
        pruefe(not diff, f"{len(diff)} Abweichungen zur eingefrorenen Datei, z. B. {diff[:3]}")
    else:
        with open(pfad, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, sort_keys=True, indent=1)
        print(f"geschrieben {pfad}")
    for m in PRUEF["meldungen"]:
        print("FEHLER:", m)
    print(f"GESAMT: {PRUEF['n']} Prüfungen, {PRUEF['fehler']} Fehler")
    return 1 if PRUEF["fehler"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
