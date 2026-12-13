"""Suchkosten eines großen Strafgewichts A (Experiment 4, eingefroren): `daten/qsg_suche_<mis|bisect|knap>.json`; `--check` rechnet neu und vergleicht.

VORAB FESTGELEGT (vor dem ersten Lauf geschrieben, 2026-12-13). Neu gemessen mit den Modulen der Demo (qsg_anneal = Kopie von qae_anneal, SplitMix64);
die Zahlen der Planung (v02_suchkosten) sind nur Erwartungen.
* Vehikel: gewichtete unabhängige Menge n = 40 (Gewichte 1..10, mittlerer Grad 4; Wahrheit: scipy milp bewiesen + eigene Verzweigung, A* nach Dinkelbach),
  Bisektion n = 24 (G(n; 0,3), Wahrheit Aufzählung), Rucksack n = 20 (Gewichte 1..15, Werte 1..20; Wahrheit DP; nur Instanzen mit derselben Schlupfbitzahl wie der Erwartungswert, damit alle QUBOs gleich groß sind).
  QUBO: Rucksack mit begrenztem Schlupf. Auswertung 12 Instanzen (Mess-Seeds ab 100000) x 40 Läufe; Abstimmung auf 5 anderen Instanzen (Abstimm-Seeds ab 9000) x 12 Läufe je Einstellung.
* Zähleinheit: Δ-Bewertungen. Budget 1000 · n_q je Lauf (SA: 1000 · n_q Vorschläge; Tabu: 1000 Iterationen mit je n_q Bewertungen).
* Messpunkte A = f · A*ref (f = 1,05; 1,5; 2; 5; 20; 100; A*ref = max(A*, 0,25)) und die Faustregeln R1 (A = S) und R2 (A = Spanne).
* Varianten: abgestimmt = je Messpunkt auf den Abstimm-Instanzen die beste Einstellung (SA: 36 Paare des Rasters von qsg_anneal; Tabu: 5 Dauern); fest = bei f = 2 abgestimmt und unverändert;
  Standard = Strohmann (SA 1,0 / 0,1, Tabu 0,2). Gleichstand bei der Abstimmung: kleinste Rasterposition. Randeinstellungen (größtes T0 oder kleinstes T0 oder kleinstes Tend) heißen RAND: Untergrenze.
* Erfolg je Lauf: die beste Energie des Laufs erreicht die Energie des Optimums (Tol. 1e-6). Bei A > A* sind alle Zustände dieser Energie zulässig und optimal (Satz, an der Aufzählung geprüft);
  bei A <= A* (Regelwerte) kann ein unzulässiger Gleichstand mitzählen: solche Instanzen werden gezählt und gedruckt (`r_nicht_ueber_astern`).
  Je Instanz der Anteil erfolgreicher Läufe; Mittel und Standardfehler über die 12 Instanzen.
* Erwartung vorab (Vergleich f = 1,5 gegen f = 20 mit `code_search`): unabhängige Menge Tabu fällt, SA fest fällt, SA abgestimmt fällt höchstens wenig oder zeigt keinen Unterschied, Abstimmung steigt bei f = 20;
  Bisektion SA abgestimmt und fest fallen, Tabu kein Unterschied, Abstimmung bei f = 20 kein Unterschied; Rucksack: alle nicht auswertbar. Abweichung: eigene Zeile in der README.
* Selbstprüfung: keine beste Energie unter der des Optimums (nur bei A > A*); Wahrheit von mis gegen zweites Verfahren; A* knapp darüber/darunter per milp.

Aufruf: <PY> -X utf8 -B tools/qsg_make_suche.py <mis|bisect|knap> [--check] < /dev/null ; am Ende `GESAMT: <n> Prüfungen, <m> Fehler`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))

import qsg_anneal as AN  # noqa: E402
import qsg_constants as C  # noqa: E402
import qsg_evaluation as EV  # noqa: E402
import qsg_probleme as P  # noqa: E402
import qsg_threshold as T  # noqa: E402

DATEN = os.path.join(os.path.dirname(HIER), "daten")
PRUEF = {"n": 0, "fehler": 0, "meldungen": []}
BUDGET_C, K_EV, K_TU, RUNS_TU, RUNS_EV = 1000, 12, 5, 12, 40
SPECS = [("f", "2"), ("f", "1.05"), ("f", "1.5"), ("f", "5"), ("f", "20"), ("f", "100"), ("R", 1), ("R", 2)]
ASTERN_BODEN = Fraction(1, 4)
TOL = 1e-6
N_KIND = {"mis": 40, "bisect": 24, "knap": 20}


def pruefe(ok, text):
    PRUEF["n"] += 1
    if not ok:
        PRUEF["fehler"] += 1
        if len(PRUEF["meldungen"]) < 40:
            PRUEF["meldungen"].append(text)


@dataclass
class Isinst:
    n: int
    A: np.ndarray
    g: np.ndarray
    const: float


def spec_name(spec) -> str:
    return f"f={spec[1]}" if spec[0] == "f" else f"R{spec[1]}"


# ---------------------------------------------------------------------------------------------------------- Instanzen und Wahrheit
def make(kind: str, seed: int) -> P.Problem:
    if kind == "mis":
        return P.make_problem("mis", 40, 4.0, seed, True)
    if kind == "bisect":
        return P.make_problem("bis", 24, 0.3 * 23, seed)
    return P.make_problem("knap", 20, seed=seed)


def instanzen(kind: str, seed0: int, K: int) -> list[P.Problem]:
    out, s = [], seed0
    kt = (4 * 20).bit_length() - 1
    while len(out) < K:
        p = make(kind, s)
        s += 1
        if kind == "knap" and p.C.bit_length() - 1 != kt:
            continue
        out.append(p)
    return out


def mis_exakt(p: P.Problem) -> int:
    """Zweites Verfahren: Verzweigen mit Schranke über Bitmasken (reines Python); Rückgabe das größte Gewicht einer unabhängigen Menge."""
    n = p.n
    adj = [0] * n
    for i, j in p.edges:
        adj[i] |= 1 << j
        adj[j] |= 1 << i
    best = 0

    def gew(m):
        return sum(p.w[i] for i in range(n) if (m >> i) & 1)

    def rec(cand, cur):
        nonlocal best
        if cur + gew(cand) <= best:
            return
        if cand == 0:
            best = max(best, cur)
            return
        v, dv = -1, -1
        for i in range(n):
            if (cand >> i) & 1:
                d = bin(adj[i] & cand).count("1")
                if d > dv:
                    v, dv = i, d
        if dv == 0:
            best = max(best, cur + gew(cand))
            return
        rec(cand & ~(1 << v) & ~adj[v], cur + p.w[v])
        rec(cand & ~(1 << v), cur)

    rec((1 << n) - 1, 0)
    return best


def milp_min_energie(p: P.Problem, A: Fraction) -> float:
    """Kleinste Energie -W + A * (Zahl verletzter Kanten) per scipy milp (y_e >= x_i + x_j - 1)."""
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


def wahrheit_mis(p: P.Problem) -> dict:
    n = p.n
    opt_milp = -_mis_milp_opt(p)  # f-Wert des Optimums (negatives Gewicht)
    opt_bb = -mis_exakt(p)
    pruefe(opt_milp == opt_bb, "MIS: milp und Verzweigung uneinig")
    lam = Fraction(0)
    for _ in range(200):
        x, v = _dinkelbach_schritt(p, -opt_milp, lam)
        if v <= 0:
            break
        W = sum(p.w[i] for i in range(n) if x[i])
        e = sum(1 for i, j in p.edges if x[i] and x[j])
        lam = Fraction(W + opt_milp, e)
    else:
        raise RuntimeError("Dinkelbach ohne Konvergenz")
    # A* knapp darüber/darunter per milp: kleinste Energie gleich -opt bzw. kleiner
    ueber = milp_min_energie(p, lam * Fraction(1001, 1000))
    unter = milp_min_energie(p, lam * Fraction(999, 1000))
    pruefe(abs(ueber - opt_milp) < 1e-6 and unter < opt_milp - 1e-9, f"MIS: A*-Probe knapp darüber/darunter ({ueber}, {unter}, opt {opt_milp})")
    return {"opt": opt_milp, "a_roh": lam, "quelle": "scipy milp + Verzweigung, A* nach Dinkelbach"}


def _mis_milp_opt(p: P.Problem) -> int:
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = p.n
    rows = []
    for i, j in p.edges:
        r = np.zeros(n)
        r[i] = r[j] = 1
        rows.append(r)
    res = milp(-np.array(p.w, float), constraints=LinearConstraint(np.array(rows), -np.inf, 1), integrality=np.ones(n), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    return int(round(-res.fun))


def _dinkelbach_schritt(p: P.Problem, opt_w: int, lam: Fraction):
    """max_x [W(x) - opt_w - lam * e(x)] per milp; Rückgabe (x gerundet, exakter Wert als Bruch)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    n, m = p.n, len(p.edges)
    rows = []
    for e, (i, j) in enumerate(p.edges):
        r = np.zeros(n + m)
        r[i], r[j], r[n + e] = 1, 1, -1
        rows.append(r)
    c = np.concatenate([-np.array(p.w, float), float(lam) * np.ones(m)])
    res = milp(c, constraints=LinearConstraint(np.array(rows), -np.inf, 1), integrality=np.concatenate([np.ones(n), np.zeros(m)]), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    x = [int(round(v)) for v in res.x[:n]]
    W = sum(p.w[i] for i in range(n) if x[i])
    e = sum(1 for i, j in p.edges if x[i] and x[j])
    return x, Fraction(W - opt_w) - lam * e


def wahrheit(kind: str, p: P.Problem) -> dict:
    if kind == "mis":
        return wahrheit_mis(p)
    a = T.analyse(p)
    return {"opt": a["opt"], "a_roh": a["a_roh"], "quelle": "Aufzählung" if kind == "bisect" else "DP"}


def a_wert(p: P.Problem, wh: dict, spec) -> Fraction:
    if spec[0] == "R":
        return Fraction(p.skala()) if spec[1] == 1 else Fraction(p.spanne())
    ref = max(wh["a_roh"], ASTERN_BODEN) if wh["a_roh"] is not None else Fraction(1)
    return Fraction(spec[1]) * ref


def zu_ising(p: P.Problem, A: Fraction) -> Isinst:
    """F = 4 E in Spin-Form: Ising-A = QUBO-Quadratik (symmetrisch), g_i = 2 lin_i + Summe_j Q_ij, const = 4 c0 + 2 Summe lin + Summe Q."""
    lin, quad, c0 = P.qubo(p, A, "begrenzt")
    nq = len(lin)
    Q = np.zeros((nq, nq))
    for (i, j), v in quad.items():
        Q[i, j] = Q[j, i] = float(v)
    lin_f = np.array([float(x) for x in lin])
    g = 2 * lin_f + Q.sum(axis=1)
    const = 4 * float(c0) + 2 * lin_f.sum() + np.triu(Q, 1).sum()
    return Isinst(nq, Q, g, const)


# ---------------------------------------------------------------------------------------------------------- Läufe
def erfolg_je_instanz(best: np.ndarray, fref: np.ndarray) -> np.ndarray:
    """best (K, runs) in F = 4E-Einheiten gegen die Energie des Optimums (K,)."""
    return np.mean(best <= fref[:, None] + TOL * np.maximum(1.0, np.abs(fref))[:, None], axis=1)


def sa_tune(insts, fref, tag):
    best, _ = AN.run_sa_grid(insts, BUDGET_C, AN.SA_GRID, RUNS_TU, tag)  # (G, K, runs)
    ps = [float(erfolg_je_instanz(best[g], fref).mean()) for g in range(len(AN.SA_GRID))]
    return AN.SA_GRID[int(np.argmax(ps))], max(ps)


def tabu_tune(insts, fref, tag):
    ps = []
    for tf in AN.TABU_F:
        best, _ = AN.run_tabu(insts, BUDGET_C, tf, RUNS_TU, tag)
        ps.append(float(erfolg_je_instanz(best, fref).mean()))
    return AN.TABU_F[int(np.argmax(ps))], max(ps)


def auswerten(algo, insts, fref, cfg, tag):
    best, _ = AN.run_sa(insts, BUDGET_C, cfg, RUNS_EV, tag) if algo == "sa" else AN.run_tabu(insts, BUDGET_C, cfg, RUNS_EV, tag)
    return erfolg_je_instanz(best, fref), best


def rand_sa(cfg) -> bool:
    return cfg[0] == max(t[0] for t in AN.SA_GRID) or cfg[0] == min(t[0] for t in AN.SA_GRID) or cfg[1] == min(t[1] for t in AN.SA_GRID)


def messe(kind: str) -> dict:
    t0 = time.time()
    ev = instanzen(kind, C.MESS_SEED0, K_EV)
    tu = instanzen(kind, C.TUNE_SEED0, K_TU)
    wh_ev = [wahrheit(kind, p) for p in ev]
    wh_tu = [wahrheit(kind, p) for p in tu]
    nq = len(P.qubo(ev[0], 1, "begrenzt")[0])
    out = {"kind": kind, "n": N_KIND[kind], "budget_c": BUDGET_C, "instanzen": K_EV, "laeufe": RUNS_EV, "abstimm_instanzen": K_TU, "abstimm_laeufe": RUNS_TU, "nq": nq,
           "seeds_mess": [C.MESS_SEED0, C.MESS_SEED0 + K_EV - 1], "seeds_abstimm": [C.TUNE_SEED0, C.TUNE_SEED0 + K_TU - 1],
           "a_roh": [None if w["a_roh"] is None else f"{w['a_roh'].numerator}/{w['a_roh'].denominator}" for w in wh_ev], "opt": [w["opt"] for w in wh_ev],
           "wahrheit_quelle": wh_ev[0]["quelle"], "zeilen": [], "regel": {}}
    fest = {}
    for si, spec in enumerate(SPECS):
        amount_ev = [a_wert(p, w, spec) for p, w in zip(ev, wh_ev)]
        amount_tu = [a_wert(p, w, spec) for p, w in zip(tu, wh_tu)]
        ev_i = [zu_ising(p, a) for p, a in zip(ev, amount_ev)]
        tu_i = [zu_ising(p, a) for p, a in zip(tu, amount_tu)]
        fref_ev = np.array([4.0 * w["opt"] for w in wh_ev])
        fref_tu = np.array([4.0 * w["opt"] for w in wh_tu])
        ueber = [a > (w["a_roh"] if w["a_roh"] is not None else Fraction(-1)) for a, w in zip(amount_ev, wh_ev)]
        if spec[0] == "R":
            out["regel"][spec_name(spec)] = {"a_median": float(np.median([float(a) for a in amount_ev])), "r_nicht_ueber_astern": int(sum(1 for u in ueber if not u)),
                                             "a_durch_astern_median": float(np.median([float(a / w["a_roh"]) for a, w in zip(amount_ev, wh_ev) if w["a_roh"] and w["a_roh"] > 0]))}
        for ai, algo in enumerate(("sa", "tabu")):
            tag_tu = C.TUNE_SEED0 + 100 * si + ai
            tag_ev = C.MESS_SEED0 + 100 * si + ai
            cfg_abg, p_tune = (sa_tune if algo == "sa" else tabu_tune)(tu_i, fref_tu, tag_tu)
            if spec == SPECS[0]:
                fest[algo] = cfg_abg
            std = AN.STANDARD_SA if algo == "sa" else AN.STANDARD_TABU
            etiketten: dict = {}
            for lab, cf in (("abgestimmt", cfg_abg), ("fest", fest[algo]), ("Standard", std)):
                etiketten.setdefault(tuple(cf) if isinstance(cf, (tuple, list)) else cf, []).append(lab)
            for cf, labs in etiketten.items():
                cfg_arg = cf
                je, best = auswerten(algo, ev_i, fref_ev, cfg_arg, tag_ev)
                for q, (u, w) in enumerate(zip(ueber, wh_ev)):
                    if u:  # nur bei A > A*: keine Lösung besser als das Optimum
                        pruefe(bool(np.all(best[q] >= fref_ev[q] - TOL * max(1.0, abs(fref_ev[q])))), f"{kind} {spec_name(spec)} {algo}: Energie unter dem Optimum (Instanz {q})")
                for lab in labs:
                    out["zeilen"].append({"spec": spec_name(spec), "algo": algo, "variante": lab, "cfg": list(cf) if isinstance(cf, tuple) else cf,
                                          "rand": bool(algo == "sa" and lab == "abgestimmt" and rand_sa(cf)), "abstimm_p": p_tune if lab == "abgestimmt" else None,
                                          "p": float(je.mean()), "se": float(je.std(ddof=1) / math.sqrt(len(je))), "je_instanz": [float(x) for x in je]})
        print(f"  {spec_name(spec)} fertig ({time.time() - t0:.0f} s)", flush=True)
    out["laufzeit_s"] = round(time.time() - t0)
    return out


def zeile(out: dict, spec: str, algo: str, variante: str) -> dict:
    return next(z for z in out["zeilen"] if z["spec"] == spec and z["algo"] == algo and z["variante"] == variante)


def verdikte(out: dict) -> dict:
    """code_search je Variante für f = 1,5 gegen f = 20 (und f = 100)."""
    v = {}
    for algo in ("sa", "tabu"):
        for var in ("abgestimmt", "fest", "Standard"):
            a, b, c100 = zeile(out, "f=1.5", algo, var), zeile(out, "f=20", algo, var), zeile(out, "f=100", algo, var)
            v[f"{algo}/{var}"] = {"1.5->20": EV.code_search(a["p"], a["se"], b["p"], b["se"]), "1.5->100": EV.code_search(a["p"], a["se"], c100["p"], c100["se"])}
    f, a = zeile(out, "f=20", "sa", "fest"), zeile(out, "f=20", "sa", "abgestimmt")
    v["abstimmung_bei_20"] = EV.code_search(f["p"], f["se"], a["p"], a["se"], loesbar=0.0)
    return v


ERWARTUNG = {
    "mis": {"sa/abgestimmt": {"klein_faellt", "kein_unterschied"}, "sa/fest": {"faellt"}, "tabu/fest": {"faellt"}, "abstimmung": {"steigt"}},
    "bisect": {"sa/abgestimmt": {"faellt"}, "sa/fest": {"faellt"}, "tabu/fest": {"kein_unterschied"}, "abstimmung": {"kein_unterschied"}},
    "knap": {k: {"nicht_auswertbar"} for k in ("sa/abgestimmt", "sa/fest", "tabu/fest")},
}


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
        if a is None or b is None:
            return [f"{pfad}: {a} gegen {b}"]
        return [] if abs(a - b) <= 1e-6 else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def main(argv):
    check = "--check" in argv
    kinds = [a for a in argv if not a.startswith("--")]
    if not kinds:
        print(__doc__)
        return 2
    os.makedirs(DATEN, exist_ok=True)
    for kind in kinds:
        out = json.loads(json.dumps(messe(kind), sort_keys=True))
        v = verdikte(out)
        out["verdikte"] = v
        for k, erw in ERWARTUNG[kind].items():
            ist = v["abstimmung_bei_20"] if k == "abstimmung" else v[k]["1.5->20"]
            print(f"  Erwartung {kind} {k}: {sorted(erw)}; gemessen {ist}: {'ok' if ist in erw else 'ABWEICHUNG'}")
        pfad = os.path.join(DATEN, f"qsg_suche_{kind}.json")
        if check:
            diff = vergleiche(out, json.load(open(pfad, encoding="utf-8")))
            pruefe(not diff, f"{kind}: {len(diff)} Abweichungen zur eingefrorenen Datei, z. B. {diff[:3]}")
        else:
            with open(pfad, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, sort_keys=True, indent=1)
            print(f"{kind}: geschrieben {pfad}")
    for m in PRUEF["meldungen"]:
        print("FEHLER:", m)
    print(f"GESAMT: {PRUEF['n']} Prüfungen, {PRUEF['fehler']} Fehler")
    return 1 if PRUEF["fehler"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
