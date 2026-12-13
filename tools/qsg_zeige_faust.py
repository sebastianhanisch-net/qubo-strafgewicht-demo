import json, os, sys
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "daten", "qsg_faust.json"), encoding="utf-8"))
for z in d["zellen"]:
    s = z["statistik"]
    print(z["problem"], z["n"], z["grad"], "A*=S", round(s["anteil_astern_gleich_s"], 3), "ok", {k: round(v, 3) for k, v in s["ok"].items()}, "ueb", {k: (round(v, 2) if v else v) for k, v in s["ueberschuss"].items()}, "medA/S", round(s["median_astern_durch_s"], 3))
for k, s in d["pool"].items():
    print("POOL", k, s["n"], "ok", {a: round(v, 3) for a, v in s["ok"].items()}, "ueb", {a: (round(v, 2) if v else v) for a, v in s["ueberschuss"].items()}, "medA/S", round(s["median_astern_durch_s"], 3), s["ok_faktor"])
print(d["entscheidung"])
