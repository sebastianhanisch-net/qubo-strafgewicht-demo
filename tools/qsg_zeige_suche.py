import json, os, sys
HIER = os.path.dirname(os.path.abspath(__file__))
for kind in ("mis", "bisect", "knap"):
    d = json.load(open(os.path.join(HIER, "..", "daten", f"qsg_suche_{kind}.json"), encoding="utf-8"))
    print("==", kind, "nq", d["nq"], "quelle", d["wahrheit_quelle"], "a_roh", d["a_roh"][:3], "Regel", d["regel"])
    for z in d["zeilen"]:
        if z["variante"] in ("abgestimmt", "fest", "Standard"):
            print(f"  {z['spec']:7} {z['algo']:5} {z['variante']:10} p={z['p']:.3f} se={z['se']:.3f} cfg={z['cfg']}{' RAND' if z['rand'] else ''}")
    print("  verdikte", {k: v for k, v in d["verdikte"].items()})
