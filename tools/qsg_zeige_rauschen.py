import json, os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
import qsg_evaluation as E
d = json.load(open(os.path.join(HIER, "..", "daten", "qsg_rauschen.json"), encoding="utf-8"))
for kind, v in d.items():
    for m, zeilen in v["zeilen"].items():
        print("==", v["label"], m)
        for z in zeilen:
            print(f"  F={z['F']:>6} sauber {z['ok_sauber']:.3f} t.01 {z['t0.01']:.3f} t.03 {z['t0.03']:.3f} se.03 {z['se0.03']:.3f}")
        for sg in ("0.01", "0.03"):
            rows = [(float(eval(z["F"])), z["ok_sauber"], z["t" + sg], z["se" + sg]) for z in zeilen]
            print(" ", sg, E.code_noise(rows))
