"""Zufalls-Seeds der Voreinstellungen suchen (damit der Titel jeder Voreinstellung für ihre Instanz gilt).

VORAB FESTGELEGT: für jede Voreinstellung mit Zufallsinstanz der kleinste Zufalls-Seed ab 1 (Standardfall: Seed 35 prüfen), der das Kriterium erfüllt:
* "Menge ungewichtet: A = S ist nur ein Gleichstand": ungewichtete unabhängige Menge, n = 12, mittlerer Grad 3, A*roh = S (= 1).
* "Bisektion: A = S liegt weit über A*": Bisektion, n = 12, mittlerer Grad 3, 8 <= S ÷ A* <= 14 (Median der Messung: 10).
* "Rucksack Einheit 4": Rucksack n = 10, kleinster Seed mit A*roh(Einheit 1) >= 2 (damit A* durch 16 sichtbar kleiner wird: >= 1/8).
* Standardfall (gewichtete Menge, n = 12, Grad 3, Seed 35): A*roh > 0 und A*roh < S (A = 2 A* ist weder trivial noch nahe an S).
Aufruf: <PY> -X utf8 -B tools/qsg_finde_seeds.py < /dev/null
"""

import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qsg_probleme as P  # noqa: E402
import qsg_threshold as T  # noqa: E402


def astern(p):
    return T.analyse(p)["a_roh"]


def erster(bed, kind, n, grad, gewichtet=True, einheit=1, ab=1, bis=400):
    for s in range(ab, bis):
        p = P.make_problem(kind, n, grad, s, gewichtet, einheit)
        a = astern(p)
        if bed(p, a):
            return s, p, a
    return None, None, None


p = P.make_problem("mis", 12, 3, 35, True)
a = astern(p)
print("Standardfall Seed 35:", a, "S =", p.skala(), "n_kanten", len(p.edges), "OK" if a is not None and 0 < a < p.skala() else "KRITERIUM VERFEHLT")
s, p, a = erster(lambda p, a: a is not None and a == p.skala(), "mis", 12, 3, gewichtet=False)
print("Menge ungewichtet A* = S: Seed", s, "A* =", a, "S =", p.skala() if p else None)
s, p, a = erster(lambda p, a: a is not None and a > 0 and 8 <= Fraction(p.skala()) / a <= 14, "bis", 12, 3)
print("Bisektion 8 <= S/A* <= 14: Seed", s, "A* =", a, "S =", p.skala() if p else None, "S/A* =", float(Fraction(p.skala()) / a) if p else None)
s, p, a = erster(lambda p, a: a is not None and a >= 2, "knap", 10, 0)
print("Rucksack A*roh >= 2: Seed", s, "A* =", a, "v_max =", max(p.v) if p else None)
if s is not None:
    p4 = P.make_problem("knap", 10, 0, s, True, 4)
    print("  Einheit 4: A* =", astern(p4), "(= A*/16 ?)", astern(p4) == a / 16)
