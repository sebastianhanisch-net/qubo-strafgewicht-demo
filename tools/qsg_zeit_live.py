"""Laufzeit einer Live-Analyse (Experiment 1 und 2) am Reglermaximum n = 20: Median über 5 Läufe, kalt (erster Lauf) und warm. Aufruf: <PY> -X utf8 -B tools/qsg_zeit_live.py < /dev/null"""

import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qsg_constants as C  # noqa: E402
import qsg_evaluation as EV  # noqa: E402

for name, s in (
    ("unabhängige Menge n = 20, Grad 8", EV.Settings(problem=C.MIS_G, n_mis=20, grad=8)),
    ("Bisektion n = 20, Grad 8", EV.Settings(problem=C.BIS, n_bis=20, grad=8)),
    ("Rucksack n = 20, Einheit 4", EV.Settings(problem=C.KNAP, n_knap=20, einheit=4)),
):
    zeiten = []
    for _ in range(5):
        t = time.perf_counter()
        EV.analyse(s)
        zeiten.append(time.perf_counter() - t)
    print(f"{name}: kalt {zeiten[0]:.2f} s, Median der 5 Läufe {statistics.median(zeiten):.2f} s")
t = time.perf_counter()
EV.analyse_slack(EV.Settings(slack_quelle=C.SLACK_QUELLEN[1]))
print(f"Schlupf-Analyse: {time.perf_counter() - t:.2f} s")
