"""Kernbotschaft und Gegenlage: der Wortlaut steht einmal hier, jede Zahl wird aus den eingefrorenen Messdaten (`daten/*.json`) eingesetzt.

Die README enthält dieselben Absätze Zeichen für Zeichen (tests/test_claims.py prüft das); ändert eine Neumessung eine Zahl, ändern sich App und Test, die README
wird nachgezogen."""

from __future__ import annotations

import qsg_constants as C
import qsg_daten as D
import qsg_evaluation as EV


def d3(x: float) -> str:
    """Anteil mit drei Nachkommastellen und Komma."""
    return f"{x:.3f}".replace(".", ",")


def d2(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def d1(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def kennzahlen() -> dict:
    """Alle Zahlen der Kernbotschaft und der Gegenlage, aus den Datendateien."""
    fa = D.faust()
    zellen_u = [z["statistik"]["anteil_astern_gleich_s"] for z in fa["zellen"] if z["problem"] == "MIS ungewichtet"]
    ue_b = fa["pool"]["Bisektion"]["ueberschuss"]["A = S"]
    ue_k = fa["pool"]["Rucksack w 1..15, v 1..20"]["ueberschuss"]["A = S"]
    mis, bis, knap = (D.suche(p) for p in C.SUCH_PROBLEME)
    z = D.such_zeile
    k = {
        "u_pool": fa["pool"]["MIS ungewichtet"]["anteil_astern_gleich_s"], "u_min": min(zellen_u), "u_max": max(zellen_u), "ue_bis": ue_b, "ue_knap": ue_k,
        "mis_sa_fest": z(mis, "f=20", "sa", "fest")["p"], "mis_sa_abg": z(mis, "f=20", "sa", "abgestimmt")["p"],
        "mis_tabu_fest_15": z(mis, "f=1.5", "tabu", "fest")["p"], "mis_tabu_fest_20": z(mis, "f=20", "tabu", "fest")["p"], "mis_tabu_abg_20": z(mis, "f=20", "tabu", "abgestimmt")["p"],
        "bis_sa_fest": z(bis, "f=20", "sa", "fest")["p"], "bis_sa_abg": z(bis, "f=20", "sa", "abgestimmt")["p"], "bis_tabu": z(bis, "f=20", "tabu", "fest")["p"],
    }
    bei15 = [zz["p"] for d in (mis, bis) for zz in d["zeilen"] if zz["spec"] == "f=1.5"]
    k["f15_min"], k["f15_max"] = min(bei15), max(bei15)
    k["knap_f15_max"] = max(zz["p"] for zz in knap["zeilen"] if zz["spec"] == "f=1.5")
    k["knap_r1_max"] = max(zz["p"] for zz in knap["zeilen"] if zz["spec"] == "R1")
    wirkung, bester = {}, {}
    for pr in C.NOISE_PROBLEME:
        for m in C.NOISE_MODELLE:
            zeilen = D.noise_zeilen(pr, m, "0.03")
            code, w, _ = EV.code_noise(zeilen)
            wirkung[(pr, m)] = (code, w)
            bester[(pr, m)] = max(t for (_, sauber, t, _) in zeilen if sauber >= 0.99)
    k["rausch_deutlich"] = sum(1 for _, w in wirkung.values() if w == "schadet_deutlich")
    k["rausch_bis_qubo_best"] = bester[(C.NOISE_PROBLEME[1], "QUBO")]
    # Treffer bei F = 32 in der Reihenfolge (Menge QUBO, Menge Ising, Bisektion QUBO, Bisektion Ising): Rauschpegel σ·c_max (Demo) und fester Pegel σ·S (Gegenprobe)
    faelle = [(pr, m) for pr in C.NOISE_PROBLEME for m in C.NOISE_MODELLE]
    k["rausch_f32"] = [D.noise_zeilen(pr, m, "0.03")[-1][2] for pr, m in faelle]
    k["rausch_f32_s"] = [D.noise_zeilen(pr, m, "0.03", fester_pegel=True)[-1][2] for pr, m in faelle]
    # Mediane S ÷ A* je Zelle (Bereich hinter dem gepoolten Median)
    for schl, name in (("bis", "Bisektion"), ("knap", "Rucksack w 1..15, v 1..20")):
        zs = [z["statistik"]["ueberschuss"]["A = S"] for z in fa["zellen"] if z["problem"] == name]
        k[f"ue_{schl}_min"], k[f"ue_{schl}_max"] = min(zs), max(zs)
    ab = D.suche_abs()
    k["abs_mis"], k["abs_bis"] = ab["mis"]["p_absolut"], ab["bisect"]["p_absolut"]
    k["se_f15"] = max(zz["se"] for d in (mis, bis) for zz in d["zeilen"] if zz["spec"] == "f=1.5")
    return k


def kernbotschaft() -> str:
    k = kennzahlen()
    return (
        "**Wer eine Aufgabe mit Nebenbedingung als Energiefunktion schreibt, bestraft jede Verletzung mit dem Strafgewicht A. Es gibt eine exakte untere Schranke A\\*: "
        "darüber sind alle energieärmsten Zustände zulässig und optimal, darunter gewinnt Unzulässiges. Faustregeln treffen A\\* je Problem verschieden: "
        f"Bei ungewichteten unabhängigen Mengen (n = 14 und 18, mittlerer Grad 2 und 4) ist der größte Koeffizient S in {d2(k['u_pool'])} der Instanzen (je Zelle {d2(k['u_min'])} bis {d2(k['u_max'])}) genau A\\* (Gleichstand); "
        f"bei Bisektion (n = 14 und 18) liegt S im Median beim {d1(k['ue_bis'])}-Fachen von A\\*, beim Rucksack (n = 14 und 30, Gewichte 1 bis 15) beim {d1(k['ue_knap'])}-Fachen "
        f"(je Zelle {d1(k['ue_bis_min'])} bis {d1(k['ue_bis_max'])} bzw. {d1(k['ue_knap_min'])} bis {d1(k['ue_knap_max'])}; der Rucksack-Wert hängt von der Gewichtseinheit ab). "
        "Für die drei Aufgaben der Demo gilt A\\* ≤ S (Reparaturargument, Beweisskizze in der Mathematischen Formulierung), also genügt jedes A > S; für andere Aufgaben folgt daraus nichts. "
        "Nach oben gibt es für die Grundzustände keine Schranke; für Annealing und Tabu (diese Instanzen, dieses Budget) gibt es Kosten: "
        f"bei A = 20 A\\* fällt Annealing mit festen Temperaturfaktoren (Temperatur = Faktor × Skala u, und u wächst mit A) auf {d3(k['mis_sa_fest'])} (gewichtete unabhängige Menge) und {d3(k['bis_sa_fest'])} (Bisektion); "
        f"bei gleichbleibender absoluter Temperatur sind es {d3(k['abs_mis'])} und {d3(k['abs_bis'])}. "
        f"Tabu hält die Bisektion ({d3(k['bis_tabu'])}), fällt aber bei der unabhängigen Menge von {d3(k['mis_tabu_fest_15'])} (bei 1,5 A\\*) auf {d3(k['mis_tabu_fest_20'])} "
        f"({d3(k['mis_tabu_abg_20'])} neu abgestimmt); mit diesem Raster holt neu abgestimmtes Annealing den Verlust nur bei der unabhängigen Menge zurück ({d3(k['mis_sa_abg'])}; Bisektion {d3(k['bis_sa_abg'])}). "
        "Zufallsinstanzen, n ≤ 40, 12 je Suchzelle.**"
    )


def gegenlage() -> str:
    k = kennzahlen()
    f32 = " / ".join(d3(x) for x in k["rausch_f32"])
    f32s = " / ".join(d3(x) for x in k["rausch_f32_s"])
    return (
        f"Gegenlage: Bei 1,5 A\\* erreichen alle fünf gemessenen Einstellungen (einschließlich des Strohmanns „Standard“) in Bisektion (n = 24) und gewichteter unabhängiger Menge (n = 40) "
        f"{d3(k['f15_min'])} bis {d3(k['f15_max'])} (Standardfehler bis {d2(k['se_f15'])}); "
        f"der Rucksack mit n = 20 ist für diese Heuristiken mit diesem Budget schon dort kaum zu lösen (höchstens {d3(k['knap_f15_max'])}; der Rucksack selbst ist exakt leicht lösbar), "
        "über den Einfluss von A lässt sich daraus nichts sagen. "
        "Unter Rauschen (σ = 0,03, eine Annahme, bezogen auf den größten programmierten Koeffizienten, der mit A wächst) "
        f"schadet großes A in {k['rausch_deutlich']} von 4 Problem-Modell-Fällen deutlich (Treffer bei F = 32: {f32} für gewichtete Menge QUBO, gewichtete Menge Ising, Bisektion QUBO, Bisektion Ising); "
        f"bei festem Pegel σ·S bleibt der Treffer bei F = 32 dagegen bei {f32s}. "
        f"Bei Bisektion mit Rauschen auf den QUBO-Koeffizienten ist der Treffer unter dieser Normierung schon am sauberen Rand fast null (höchstens {d3(k['rausch_bis_qubo_best'])})."
    )


def zahlen() -> list[tuple[str, str, str]]:
    """Alle Zahlen der README-Tabelle „Befunde“ als (Aussage, Zahlen, Datei); die Zahlen werden aus den Datendateien gesetzt, tests/test_claims.py prüft, dass die README sie wörtlich enthält
    und rechnet Stichproben aus den Erzeugern nach."""
    fa = D.faust()
    pool = fa["pool"]
    u, g, b, r = (pool[n] for n in ("MIS ungewichtet", "MIS gewichtet 1..10", "Bisektion", "Rucksack w 1..15, v 1..20"))
    zellen_u = [z["statistik"]["anteil_astern_gleich_s"] for z in fa["zellen"] if z["problem"] == "MIS ungewichtet"]
    sk, en = D.skala(), D.entartung()
    out = [
        ("Anteil der Instanzen mit A* = S, ungewichtete unabhängige Menge (n = 14 und 18, mittlerer Grad 2 und 4; gepoolt; je Zelle)", f"{d3(u['anteil_astern_gleich_s'])} ({d3(min(zellen_u))} bis {d3(max(zellen_u))})", "daten/qsg_faust.json"),
        ("Anteil mit A = S über A*: ungewichtete Menge / gewichtete Menge / Bisektion / Rucksack", " / ".join(d3(s["ok"]["A = S"]) for s in (u, g, b, r)), "daten/qsg_faust.json"),
        ("Anteil mit A = 1,5 S über A*: dieselben vier", " / ".join(d3(s["ok"]["A = 1,5 S"]) for s in (u, g, b, r)), "daten/qsg_faust.json"),
        ("Median S ÷ A* (A = S ist so viel mal A*; gepoolt über n = 14 und 18, Rucksack n = 14 und 30, Gewichte 1 bis 15): dieselben vier", " / ".join(d2(s["ueberschuss"]["A = S"]) for s in (u, g, b, r)), "daten/qsg_faust.json"),
        ("Rucksack, Anteil mit A = ¼ v_max über A*: Einheit 1 / 2 / 3 / 4; Gewichte 1 bis 15", " / ".join(d3(sk["je_k"][k]["ok_viertel_vmax"]) for k in ("1", "2", "3", "4")) + f"; {d3(sk['gewichte_1_15']['ok_viertel_vmax'])}", "daten/qsg_skala.json"),
    ]
    for anteil in ("0.3", "0.5", "0.7"):
        e = en["anteile"][anteil]
        out.append((f"Schlupf, Budgetanteil {anteil.replace('.', ',')}: Anteil mit mehr Grundzustände als optimale Auswahlen, unär / begrenzt / binär",
                    " / ".join(d3(e[k]["anteil"]) for k in ("unär", "begrenzt", "binär")), "daten/qsg_entartung.json"))
    for key, name in (("mis", "unabhängige Menge (n = 40)"), ("bisect", "Bisektion (n = 24)")):
        ds = D.lade(f"suche_{key}")
        for spec, lab in (("f=1.5", "1,5 A*"), ("f=5", "5 A*"), ("f=20", "20 A*")):
            teile = [d3(D.such_zeile(ds, spec, a_, v)["p"]) for a_, v in (("sa", "abgestimmt"), ("sa", "fest"), ("sa", "Standard"), ("tabu", "fest"), ("tabu", "abgestimmt"))]
            out.append((f"Suchkosten {name}, bei {lab}: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt", " / ".join(teile), f"daten/qsg_suche_{key}.json"))
        teile = [d3(D.such_zeile(ds, "R1", a_, v)["p"]) for a_, v in (("sa", "abgestimmt"), ("sa", "fest"), ("tabu", "fest"))]
        out.append((f"Suchkosten {name}, bei A = S (Median A ÷ A* {d1(ds['regel']['R1']['a_durch_astern_median'])}): Annealing abgestimmt / fest, Tabu fest", " / ".join(teile), f"daten/qsg_suche_{key}.json"))
    ds = D.lade("suche_knap")
    teile = [d3(D.such_zeile(ds, "f=1.5", a_, v)["p"]) for a_, v in (("sa", "abgestimmt"), ("sa", "fest"), ("tabu", "fest"))]
    out.append(("Suchkosten Rucksack (n = 20), bei 1,5 A*: Annealing abgestimmt / fest, Tabu fest", " / ".join(teile), "daten/qsg_suche_knap.json"))
    for pr in C.NOISE_PROBLEME:
        for m in C.NOISE_MODELLE:
            zeilen = D.noise_zeilen(pr, m, "0.03")
            code, wirkung, _ = EV.code_noise(zeilen)
            bester = max((z for z in zeilen if z[1] >= 0.99), key=lambda z: z[2])
            out.append((f"Rauschen σ = 0,03, {pr.split(' (')[0]}, {m}: bester Treffer bei sauberem Grundzustand (F); Treffer bei F = 32; Urteil",
                        f"{d3(bester[2])} (F = {EV.f_etikett(bester[0])}); {d3(zeilen[-1][2])}; {code}, {wirkung}", "daten/qsg_rauschen.json"))
    k = kennzahlen()
    out.append(("Rauschen σ = 0,03 bei festem Pegel σ·S statt σ·c_max (Gegenprobe), Treffer bei F = 32: gewichtete Menge QUBO / gewichtete Menge Ising / Bisektion QUBO / Bisektion Ising",
                " / ".join(d3(x) for x in k["rausch_f32_s"]), "daten/qsg_rauschen_s.json"))
    ab = D.suche_abs()
    for key, name in (("mis", "gewichtete unabhängige Menge (n = 40)"), ("bisect", "Bisektion (n = 24)")):
        out.append((f"Annealing fest bei 20 A*, {name}: mit festen Temperaturfaktoren / mit absoluter Temperatur (die der festen Einstellung bei 2 A*)",
                    f"{d3(ab[key]['p_relativ'])} / {d3(ab[key]['p_absolut'])}", "daten/qsg_suche_abs.json"))
    out.append(("Skala u des Annealings, Median u(20 A*) ÷ u(2 A*): unabhängige Menge / Bisektion", f"{d1(ab['mis']['u_verhaeltnis_median'])} / {d1(ab['bisect']['u_verhaeltnis_median'])}", "daten/qsg_suche_abs.json"))
    return out
