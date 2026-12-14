"""Wie groß muss das Strafgewicht sein? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 2 der Linie „Ising und QUBO“: das Strafgewicht A, mit dem eine Nebenbedingung in eine Energiefunktion geschrieben wird. Die exakte Untergrenze A* wird je Instanz
aus der Aufzählung aller Zustände bestimmt (live bis n = 20); Faustregeln, Schlupfkodierung, Suchkosten und Rauschen sind eingefrorene Messungen aus `daten/`.

Lauffähig mit: streamlit run app.py
"""

from fractions import Fraction

import streamlit as st

import qsg_constants as C
import qsg_daten as D
import qsg_evaluation as EV
import qsg_probleme as P
import qsg_texte as TX
from qsg_evaluation import Settings, f_etikett, zahl
from qsg_layout import dunkles_design, kopf_css
from qsg_presets import (
    SETTING_SPECS,
    aktuell_sichtbar,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sichtbar,
    sidebar_presets,
    sync_query_params,
)
from qsg_visualization import build_faust, build_rauschen, build_schlupf, build_schwelle, build_suche

st.set_page_config(page_title="Wie groß muss das Strafgewicht sein? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analyse(settings):
    return EV.analyse(settings)


@st.cache_data(show_spinner=False)
def _slack(settings):
    return EV.analyse_slack(settings)


def kodiere(f: str) -> str:
    """Anzeige eines Faktors: „3/2 A*“; die Null steht ohne A*."""
    return "0" if f == "0" else f"{f} A*"


def a_text(a_roh) -> str:
    if a_roh is None:
        return "– (kein unzulässiger Zustand)"
    if a_roh > 0:
        return zahl(a_roh)
    return f"höchstens 0 (A*roh = {zahl(a_roh)})"


def komma(x: float, stellen: int = 3) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in qsg_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Wie groß muss das Strafgewicht sein?")
st.markdown(
    """
Wer eine Aufgabe mit **Nebenbedingung** als **Energiefunktion** schreibt (als QUBO oder Ising-Modell, siehe die erste Demo der Linie), bestraft jede Verletzung mit dem
**Strafgewicht** (*penalty weight*) **A**. Hier wird A nicht geraten, sondern gemessen: Für jede Instanz gibt es eine **exakte untere Schranke A\\***, und die Demo zeigt,
wie gut Faustregeln sie treffen, was ein zu großes A einer Suche kostet und was Rauschen daran ändert.

Weiter unten: die Abschnitte **🔬 Experimente 2 bis 5**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/strafgewicht-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Wer eine Regel in eine Kostenzahl (Energie) einbaut, die ein Suchprogramm möglichst klein machen soll, bestraft jede Verletzung mit einem **Strafgewicht**. Ist es zu klein, lohnt sich der Regelbruch, und die beste Lösung der Vorschrift ist unerlaubt. Die Demo berechnet für jede Aufgabe die **Mindeststrafe** exakt: Darüber sind alle besten Lösungen erlaubt und optimal, genau darauf gibt es einen Gleichstand, darunter gewinnt der Regelbruch. Dann misst sie, wie gut Faustregeln die Mindeststrafe treffen, was ein zu großes Strafgewicht einem Suchverfahren kostet und was angenommenes Rauschen in den Zahlen daran ändert. Die Bedingungen jeder Aussage stehen bei den Experimenten; sie gelten nur für die erfundenen Zufallsaufgaben der Demo.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/strafgewicht-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.markdown(TX.kernbotschaft())
st.markdown(TX.gegenlage())

with st.expander("So funktioniert das Strafgewicht", expanded=True):
    st.markdown(
        """
1. **Energie.** Aus dem Zielwert f(x) und der Strafe pen(x) (null genau für zulässige x) wird E(x) = f(x) + A·pen(x). Gesucht ist der **Grundzustand** (*ground state*), also der Zustand
   mit der kleinsten Energie. Er soll zulässig und optimal sein.
2. **Untergrenze.** Zu jeder Strafstufe pen = k gehört der Zustand mit dem kleinsten Zielwert f_k. Er verliert gegen den besten zulässigen Zustand (Zielwert opt) genau dann, wenn
   f_k + A·k > opt. A* ist der größte Wert von (opt − f_k) ÷ k über alle Stufen k > 0.
3. **Darüber, genau darauf, darunter.** Für A > A* sind alle Grundzustände zulässig und optimal; für A = A* > 0 gibt es einen Gleichstand mit einem unzulässigen Zustand (Sonderfälle A\\*roh ≤ 0: Expander „Mathematische Formulierung“); darunter gewinnt Unzulässiges.
   Nach oben gibt es für die Grundzustände **keine** Schranke; für Annealing und Tabu (diese Instanzen, dieses Budget) gibt es Kosten (Experiment 4).

**Handbeispiel A (erfunden):** ein Pfad aus drei Knoten mit Gewichten 3, 4, 3; die Kanten sind 1–2 und 2–3, gesucht ist die gewichtsreichste Menge ohne zwei benachbarte Knoten.
Die Tabelle zeigt alle acht Zustände; die Spalten rechts sind die Energien bei drei Werten von A. Bei A = 3/2 hat {1, 2, 3} die kleinste Energie (unzulässig), bei A = 2 teilen
sich {1, 3} und {1, 2, 3} den kleinsten Wert (Gleichstand), bei A = 3 gewinnt {1, 3}.
        """
    )
    st.dataframe(EV.zustandstabelle(P.HAND[C.HAND_NAMEN[0]], [Fraction(3, 2), Fraction(2), Fraction(3)]), hide_index=True, width="stretch")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Aufgabe (Experimente 1 und 2)**")
    st.selectbox("Aufgabe", C.PROBLEME, key="problem", help="Fünf erfundene Handbeispiele, per Hand nachgerechnet, und vier Zufallsinstanzen.")
    vis = sichtbar(st.session_state["problem"], "")
    if "n_mis" in vis:
        st.slider("Knoten n", *bounds("n_mis"), key="n_mis", help="Aufzählung aller 2^n Zustände, live bis n = 20.")
    if "n_bis" in vis:
        st.slider("Knoten n (gerade)", *bounds("n_bis"), step=2, key="n_bis", help="Bisektion teilt die Knoten in zwei gleich große Hälften.")
    if "n_knap" in vis:
        st.slider("Gegenstände n", *bounds("n_knap"), key="n_knap", help="Rucksack: A* kommt aus einer Tabelle über das Gesamtgewicht, nicht aus der Aufzählung.")
    if "grad" in vis:
        st.slider("Mittlerer Grad", *bounds("grad"), key="grad", help="Mittlere Zahl der Nachbarn je Knoten (Zufallsgraph).")
    if "einheit" in vis:
        st.slider("Gewichtseinheit k", *bounds("einheit"), key="einheit", help="Alle Gewichte und das Budget mal k: A* wird durch k² geteilt.")
    if "seed" in vis:
        st.number_input("Zufalls-Seed der Instanz", *bounds("seed"), key="seed", step=1)
        st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    st.select_slider("Strafgewicht A", options=C.A_FAKTOREN, key="a_faktor", format_func=kodiere,
                     help="A als Vielfaches von A*. Ist A* höchstens 0 (oder gibt es keinen unzulässigen Zustand), zählt der Faktor mal S, der Skala der Zielfunktion.")
    st.markdown("**Schlupf (Experiment 3)**")
    st.selectbox("Instanz", C.SLACK_QUELLEN, key="slack_quelle")
    if st.session_state["slack_quelle"] == C.SLACK_QUELLEN[1]:
        st.select_slider("Budgetanteil", options=C.SLACK_ANTEILE, key="slack_anteil", format_func=lambda a: a.replace(".", ","),
                         help="Anteil der Gesamtgewichte, den das Budget erlaubt.")
        st.number_input("Zufalls-Seed (Schlupf)", *bounds("slack_seed"), key="slack_seed", step=1)
    st.select_slider("Strafgewicht A (Schlupf)", options=C.SLACK_A_FAKTOREN, key="slack_a_faktor", format_func=kodiere)
    st.markdown("**Suchkosten (Experiment 4)**")
    st.selectbox("Aufgabe", C.SUCH_PROBLEME, key="such_problem")
    st.markdown("**Rauschen (Experiment 5)**")
    st.selectbox("Aufgabe", C.NOISE_PROBLEME, key="noise_problem")
    st.selectbox("Rauschen auf", C.NOISE_MODELLE, key="noise_modell", help="QUBO: auf die Koeffizienten der QUBO-Matrix. Ising: auf die Koeffizienten h und J.")
    st.selectbox("σ (Annahme)", C.NOISE_SIGMAS, key="noise_sigma", format_func=lambda s: "σ = " + s.replace(".", ","),
                 help="Standardabweichung des Rauschens, bezogen auf den größten programmierten Koeffizienten. Eine Annahme, keine Messung an Hardware.")

sichtbar_jetzt = aktuell_sichtbar()
sync_query_params({k: st.session_state[k] for k in SETTING_SPECS if k in sichtbar_jetzt})
try:
    for k in SETTING_SPECS:
        if k not in sichtbar_jetzt and SETTING_SPECS[k].url_param in st.query_params:
            del st.query_params[SETTING_SPECS[k].url_param]
except Exception:
    pass

settings = Settings(**{k: st.session_state[k] for k in SETTING_SPECS})
a = _analyse(settings)
p = a["p"]

# --- Ergebnis (Experiment 1) ------------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Ergebnis: A* dieser Instanz")
m1, m2, m3 = st.columns(3)
m1.metric("A* (Untergrenze)", a_text(a["a_roh"]), help="Größtes (opt − f_k) ÷ k über alle Strafstufen k > 0. A = A* ist ein Gleichstand, erst A > A* genügt.")
m2.metric(f"Gewähltes A ({'Vielfaches von A*' if a['bezug'] == 'A*' else 'Vielfaches von S'})", zahl(a["A"]), delta=f"Skala S = {p.skala()}", delta_color="off")
g = a["grund"]
m3.metric("Grundzustände bei diesem A", f"{g['anzahl']}", delta=f"davon unzulässig: {g['unzulaessig']}", delta_color="inverse" if g["unzulaessig"] else "off")
st.plotly_chart(build_schwelle(a["opt"], a["stufen"], a["A"], a["a_roh"]), width="stretch", key="schwelle_chart")
bestimm = f" Bestimmend ist die Strafstufe {', '.join(str(k) for k in a['bestimmend'])}." if a["bestimmend"] else ""
st.caption(
    f"Jeder Punkt: der beste Zustand einer Strafstufe (Zahl verletzter Bedingungen, bei der Bisektion und beim Rucksack das Quadrat der Abweichung). Die Raute ist der beste zulässige Zustand "
    f"(Zielwert {a['opt']}). Die blaue Gerade ist die Linie gleicher Energie wie dieser Zustand: Punkte darüber (grün) haben bei diesem A eine größere Energie und verlieren, "
    f"Punkte auf der Geraden (gelb) teilen sich den kleinsten Wert, Punkte darunter (rot) gewinnen und sind unzulässig.{bestimm}"
)

st.markdown("## ❓ Kernfrage: Ab welchem A sind alle Grundzustände zulässig und optimal?")
art, text = a["verdikt"]
getattr(st, art)(text)

st.markdown("---")

# --- Experiment 2: Faustregeln ---------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Wie gut treffen Faustregeln A*?")
st.caption("Regeln: A = S (größter Koeffizient der Zielfunktion), 1,5 S, 2 S und die Spanne (Summe der Beträge aller Koeffizienten). „Anteil“ = Anteil der Instanzen, bei denen der Regelwert über A* liegt.")
fa = D.faust()
pool = fa["pool"]
zeilen = []
for name, s in pool.items():
    zeilen.append({"Problem": name, "Instanzen": s["n"], "Anteil A = S": komma(s["ok"]["A = S"]), "Anteil A = 1,5 S": komma(s["ok"]["A = 1,5 S"]), "Anteil A = 2 S": komma(s["ok"]["A = 2 S"]),
                   "Median S ÷ A*": komma(s["ueberschuss"]["A = S"], 2), "Median A* ÷ S": komma(s["median_astern_durch_s"], 3)})
st.dataframe(zeilen, hide_index=True, width="stretch")
st.plotly_chart(build_faust(pool), width="stretch", key="faust_chart")
art, text = EV.verdict_faust(pool)
getattr(st, art)(text)
kz = TX.kennzahlen()
st.caption("Zufallsinstanzen (Zufalls-Seeds ab 100000): ungewichtete und gewichtete (Gewichte 1 bis 10) unabhängige Menge (n = 14 und 18; mittlerer Grad 2 und 4), Bisektion (n = 14 und 18), Rucksack (n = 14 und 30) mit Gewichten 1 bis 15 und Werten 1 bis 20. "
           f"Die Zahlen sind über zwei Größen gepoolt und streuen je Zelle: der Median S ÷ A* liegt bei der Bisektion zwischen {komma(kz['ue_bis_min'], 1)} und {komma(kz['ue_bis_max'], 1)}, beim Rucksack zwischen {komma(kz['ue_knap_min'], 1)} und {komma(kz['ue_knap_max'], 1)} "
           "(und hängt beim Rucksack von der Gewichtseinheit ab, siehe unten). Jede Zahl steht in `daten/qsg_faust.json`.")
st.info("**Für die drei Aufgaben gilt A\\* ≤ S** (Reparaturargument, Beweisskizze in der Mathematischen Formulierung): jedes A > S genügt, auch 1,5 S und 2 S. Die Tabelle zeigt nur, wie weit A = S in diesen Zufallsinstanzen über A\\* liegt; "
        "für andere Aufgaben, Strafterme und Skalen folgt daraus nichts.")

st.markdown("**Dieselben Regeln für die Instanz oben (live):**")
for regel, (wert, (art, text)) in a["regeln"].items():
    getattr(st, art)(text)

st.markdown("**Gewichtseinheit beim Rucksack (eingefroren).** Der Regelwert „A = ¼ v_max“ (v_max = größter Wert) ist nicht skaleninvariant:")
sk = D.skala()
st.dataframe([{"Gewichtseinheit k": k, "Anteil mit A = ¼ v_max über A*": komma(sk["je_k"][k]["ok_viertel_vmax"]), "Median A* ÷ v_max": komma(sk["je_k"][k]["median_astern_durch_vmax"], 4)} for k in ("1", "2", "3", "4")]
             + [{"Gewichtseinheit k": "Gewichte 1 bis 15", "Anteil mit A = ¼ v_max über A*": komma(sk["gewichte_1_15"]["ok_viertel_vmax"]), "Median A* ÷ v_max": komma(sk["gewichte_1_15"]["median_astern_durch_vmax"], 4)}],
             hide_index=True, width="stretch")
art, text = EV.verdict_skala(sk)
getattr(st, art)(text)
st.caption(f"{sk['instanzen']} Zufallsinstanzen mit n = 8, Gewichte 1 bis 4 mal k, Werte 1 bis 10 (Zeile „Gewichte 1 bis 15“: derselbe Erzeuger mit Gewichten bis 15). Offen: warum bei Einheit 1 ein größerer Gewichtsbereich dasselbe bewirkt wie eine größere Einheit.")

st.markdown("---")

# --- Experiment 3: Schlupf --------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Ändert die Schlupfkodierung A* oder die Zahl der Grundzustände?")
st.caption("Die Nebenbedingung „Gewicht höchstens C“ wird mit Schlupfbits y zur Gleichung w·x + c·y = C; die Strafe ist (w·x + c·y − C)². Kodierungen von y: binär (Zweierpotenzen), begrenzt (Zweierpotenzen, das letzte Bit auf den Rest begrenzt, so dass genau 0 bis C erreichbar sind) und unär (C Bits mit Koeffizient 1).")
sl = _slack(settings)
sp = sl["p"]
c1, c2 = st.columns(2)
c1.metric("A* dieser Instanz (in allen Kodierungen gleich)", a_text(sl["a_roh"]))
c2.metric("Gewähltes A (Schlupf)", zahl(sl["A"]))
st.dataframe([{"Kodierung": k, "Schlupfbits": v["bits"], "optimale Auswahlen": v["n_opt"], "Grundzustände": v["g"], "Schlupf-Vielfachheit": komma(v["g"] / v["n_opt"], 2)} for k, v in sl["vielf"].items()],
             hide_index=True, width="stretch")
st.plotly_chart(build_schlupf(sl["vielf"]), width="stretch", key="schlupf_chart")
art, text = sl["verdikt"]
getattr(st, art)(text)
st.caption(f"Instanz: {sp.n} Gegenstände, Gewichte {', '.join(str(x) for x in sp.w)}, Werte {', '.join(str(x) for x in sp.v)}, Budget C = {sp.C}. "
           "Die Zahl der Grundzustände je optimaler Auswahl ist die Zahl der Schlupfbelegungen mit passender Summe (gezählt, in den Tests an der vollen Aufzählung über Auswahl und Schlupf geprüft). "
           "„Schlupf-Vielfachheit“ = Grundzustände ÷ optimale Auswahlen; mit der „Entartung“ der ersten Demo der Linie ist das nicht dasselbe.")
en = D.entartung()
st.markdown(f"**Wie oft ist das so? ({en['instanzen']} Zufallsinstanzen mit 8 Gegenständen, A = 2 v_max, eingefroren)**")
st.dataframe([{"Budgetanteil": k.replace(".", ","), **{f"{kod}: Anteil mit mehr Grundzuständen als optimalen Auswahlen": f"{komma(v[kod]['anteil'])} (± {komma(v[kod]['se'])})" for kod in ("binär", "begrenzt", "unär")}}
              for k, v in en["anteile"].items()], hide_index=True, width="stretch")
st.caption("Standardfehler in Klammern. Mehr Grundzustände als optimale Auswahlen heißt: mindestens eine Auswahl hat mehrere Schlupfbelegungen, die zur selben Energie führen.")

st.markdown("---")

# --- Experiment 4: Suchkosten -----------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Was kostet ein zu großes A die Suche?")
ds = D.suche(settings.such_problem)
st.caption(
    f"Je Punkt: Anteil der Läufe, die einen zulässigen und optimalen Zustand liefern (Mittel über {ds['instanzen']} Instanzen mit je {ds['laeufe']} Läufen, Budget {ds['budget_c']}·{ds['nq']} Bewertungen der Energieänderung je Lauf, "
    f"Fehlerbalken = Standardfehler über die Instanzen). Annealing (*simulated annealing*) und Tabu-Suche (*tabu search*) auf der Ising-Form der Aufgabe, A = f · max(A*, 0,25). "
    f"„neu abgestimmt“: für jedes f auf {ds['abstimm_instanzen']} anderen Instanzen gewählt; „fest“: bei A = 2 A* abgestimmt und dann nicht mehr geändert (beim Annealing sind das feste Temperaturfaktoren: die Temperatur ist Faktor × Skala u, und u wächst mit A); "
    "„Standard“: ein Strohmann (Annealing 1,0 und 0,1, Tabu-Dauer 0,2 n)."
)
st.plotly_chart(build_suche(ds), width="stretch", key="suche_chart")
ze = D.such_zeile
tab = []
for spec, lab in (("f=1.5", "1,5 A*"), ("f=5", "5 A*"), ("f=20", "20 A*"), ("f=100", "100 A*"), ("R1", "A = S"), ("R2", "A = Spanne")):
    zeile = {"A": lab}
    for algo, var, name in (("sa", "abgestimmt", "Annealing neu abgestimmt"), ("sa", "fest", "Annealing fest"), ("sa", "Standard", "Annealing Standard"), ("tabu", "fest", "Tabu fest"), ("tabu", "abgestimmt", "Tabu neu abgestimmt")):
        z = ze(ds, spec, algo, var)
        zeile[name] = komma(z["p"]) + ("*" if z["rand"] else "")
    tab.append(zeile)
st.dataframe(tab, hide_index=True, width="stretch")
st.caption(f"* Die abgestimmte Einstellung liegt am Rand des Rasters: der Wert ist eine Untergrenze. Standardfehler bis {komma(max(z['se'] for z in ds['zeilen']), 2)}. "
           f"Regel A = S: Median A ÷ A* = {komma(ds['regel']['R1']['a_durch_astern_median'], 1)}; A = Spanne: {komma(ds['regel']['R2']['a_durch_astern_median'], 1)}.")
for algo, var, name in (("sa", "abgestimmt", "Annealing neu abgestimmt"), ("sa", "fest", "Annealing fest"), ("sa", "Standard", "Annealing Standard"), ("tabu", "fest", "Tabu fest"), ("tabu", "abgestimmt", "Tabu neu abgestimmt")):
    z1, z2 = ze(ds, "f=1.5", algo, var), ze(ds, "f=20", algo, var)
    art, text = EV.verdict_search(name, z1["p"], z1["se"], z2["p"], z2["se"], "1,5", "20")
    getattr(st, art)(text)
zf, za = ze(ds, "f=20", "sa", "fest"), ze(ds, "f=20", "sa", "abgestimmt")
art, text = EV.verdict_abstimmung("Annealing", zf["p"], zf["se"], za["p"], za["se"], "20")
getattr(st, art)(text)
ab = D.suche_abs().get(C.SUCH_KEY[settings.such_problem])
if ab is not None:
    st.info(f"**Gegenprobe absolute Temperatur (bei A = 20 A\\*):** Annealing mit festen Temperaturfaktoren erreicht {komma(ab['p_relativ'])}; hält man stattdessen die absoluten Temperaturen der festen Einstellung bei 2 A\\* fest "
            f"(die Skala u ist bei 20 A\\* im Median das {komma(ab['u_verhaeltnis_median'], 1)}-Fache von u bei 2 A\\*), erreicht es {komma(ab['p_absolut'])} (Standardfehler {komma(ab['se_absolut'])}, {ab['instanzen']} Instanzen). "
            + ("Der Einbruch hängt hier also an der mitwachsenden Temperaturskala (Deutung der Gegenprobe)." if ab["p_absolut"] >= 0.5 else
               "Der Einbruch bleibt bei festen Temperaturen bestehen: Einzelflips überwinden bei großem A die Energiebarrieren nicht mehr (Deutung)."))
r1 = {n: ze(ds, "R1", a_, v) for n, a_, v in (("Annealing neu abgestimmt", "sa", "abgestimmt"), ("Annealing fest", "sa", "fest"), ("Tabu fest", "tabu", "fest"))}
st.info("**Faustregel A = S aus Sicht der Suche:** " + ", ".join(f"{n} {komma(z['p'])}" for n, z in r1.items()) + f" (Median A ÷ A* = {komma(ds['regel']['R1']['a_durch_astern_median'], 1)}). "
        "„Im Grundzustand zulässig und optimal“ heißt nicht „für ein Suchverfahren brauchbar“: Ein Rasterpunkt mit hohem Anteil beweist keine Aussage über andere Aufgabenfamilien oder Größen.")

st.markdown("---")

# --- Experiment 5: Rauschen -------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Gibt es ein Fenster für A, wenn die Koeffizienten rauschen?")
zn = D.noise_zeilen(settings.noise_problem, settings.noise_modell, settings.noise_sigma)
zs = D.noise_zeilen(settings.noise_problem, settings.noise_modell, settings.noise_sigma, fester_pegel=True)
st.caption(
    "**σ ist eine Annahme, keine Messung an Hardware.** Auf jeden programmierten Koeffizienten wird eine Normalzahl mit Standardabweichung σ mal dem größten programmierten Betrag c_max addiert (c_max wächst mit A); "
    "„Treffer“: der Grundzustand der verrauschten Aufgabe ist zulässig und optimal. F = A ÷ S (S: größter Koeffizient der Zielfunktion), ein Faktor-2-Gitter, kein gemessenes Fenster. "
    "n = 14, 100 Instanzen, 10 Ziehungen je Instanz; Fehlerbalken = Standardfehler über die Instanzen."
)
st.plotly_chart(build_rauschen(zn, zs), width="stretch", key="rausch_chart")
st.dataframe([{"F = A ÷ S": f_etikett(f), "ohne Rauschen (sauber)": komma(s), "Treffer, Pegel σ·c_max (wächst mit A)": komma(t), "Standardfehler": komma(se),
               "Treffer, fester Pegel σ·S (Gegenprobe)": komma(t2), "Standardfehler (fester Pegel)": komma(se2)} for (f, s, t, se), (_, _, t2, se2) in zip(zn, zs)],
             hide_index=True, width="stretch")
art, text = EV.verdict_noise(zn)
getattr(st, art)(text)
art, text = EV.verdict_noise(zs, pegel="S")
st.info("**Gegenprobe mit festem Pegel σ·S** (S unabhängig von A; sonst dieselben Instanzen, Zufalls-Seeds und Ziehungen): " + text)
st.caption("Die Normierung σ·c_max wirkt in allen vier Problem-Modell-Fällen: c_max wächst mit A (bei Bisektion mit Rauschen auf den QUBO-Koeffizienten bestimmt die Diagonale A·(1 − n) den größten Koeffizienten), also wächst der absolute Pegel mit A. "
           "Ob reale Hardware den Pegel eher mit c_max oder fest hat, sagt die Demo nicht. "
           "Der Anteil „sauber“ ist der Anteil der Instanzen, bei denen der Grundzustand ohne Rauschen zulässig und optimal ist; Treffer über diesem Anteil entstehen, wenn Rauschen einen Gleichstand knapp unter A* kippt.")

st.markdown("---")

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Gesucht ist der exakte Grundzustand.** | Ein Suchverfahren findet ihn bei großem A nicht immer: Annealing mit festen Temperaturfaktoren (Temperatur = Faktor × Skala u, und u wächst mit A) erreicht bei 20 A* nur {TX.d3(kz['mis_sa_fest'])} (gewichtete unabhängige Menge) und {TX.d3(kz['bis_sa_fest'])} (Bisektion); bei gleichbleibender absoluter Temperatur sind es {TX.d3(kz['abs_mis'])} und {TX.d3(kz['abs_bis'])}. | Experiment 4 |
| **Zufallsinstanzen, n ≤ 40, 12 Instanzen je Suchzelle.** | Andere Familien und Größen sind nicht gemessen; die Standardfehler der Suchkosten sind groß. Ob ein Verfahren mit A mitwächst, lässt sich daraus nicht auf andere Aufgaben übertragen. | – |
| **Rucksack mit n = 20 (27 Binärvariablen).** | Schon bei 1,5 A* erreicht keine der gemessenen Einstellungen (Annealing, Tabu; dieses Budget) mehr als {TX.d3(kz['knap_f15_max'])}: der Rucksack ist exakt leicht lösbar, schwach sind diese Heuristiken; über den Einfluss von A lässt sich beim Rucksack-Annealing nichts sagen. | – |
| **Quadratische Strafe und Schlupfbits.** | Andere Strafterme (zum Beispiel ohne Schlupf) und andere Kodierungen sind nicht gemessen; die Zahl der Grundzustände hängt von der Schlupfkodierung ab. | Experiment 3 |
| **Rauschen mit σ = 0,01 oder 0,03.** | Eine Annahme, keine Hardwaremessung; gemessen nur mit n = 14. Welches σ ein Gerät hat und ob sein Pegel mit dem größten programmierten Koeffizienten (der mit A wächst) oder fest ist, sagt die Demo nicht: bei festem Pegel σ·S fällt der Treffer bei F = 32 nicht ({' / '.join(TX.d3(x) for x in kz['rausch_f32_s'])}). | Experiment 5 |
| **Aufzählung bis n = 20.** | Darüber braucht A* ein exaktes Verfahren oder eine Heuristik; der Rucksack läuft über die Gewichtstabelle auch größer. | – |
| **Diskrete Aufgaben mit Strafterm.** | Bei kontinuierlichen Aufgaben wächst das Strafgewicht schrittweise; das zeigt [straf-barriere-demo](https://github.com/sebastian-hanisch/straf-barriere-demo). | straf-barriere-demo |
| **Harte oder weiche Nebenbedingung.** | Dort ist die Untergrenze ein Multiplikator λ*, nicht ein Strafgewicht: [hart-gegen-weich-demo](https://github.com/sebastian-hanisch/hart-gegen-weich-demo); die Rangfolge statt Gewichtung zeigt [lexikographisch-demo](https://github.com/sebastian-hanisch/lexikographisch-demo). | hart-gegen-weich-demo, lexikographisch-demo |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/strafgewicht-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist eine Aufgabe mit Zielwert f(x) über Ja/Nein-Entscheidungen x und einer Strafe pen(x), die genau für erlaubte Zustände null ist. Gesucht ist das kleinste Strafgewicht A, ab dem alle Zustände kleinster Energie erlaubt und optimal sind.

| Symbol | Bedeutung |
|---|---|
| $x \in \{0,1\}^n$ | Zustand: $n$ Ja/Nein-Entscheidungen |
| $f(x)$ | Zielwert (soll klein werden) |
| $\mathrm{pen}(x)$ | Strafe: null genau für zulässige Zustände (Nebenbedingung erfüllt) |
| $A$ | Strafgewicht, $A \ge 0$ |
| $E(x)$ | Energie $f(x) + A \cdot \mathrm{pen}(x)$; Grundzustände sind die Zustände kleinster Energie (nicht zu verwechseln mit der Kantenmenge $E$ des Graphen in der Strafe der unabhängigen Menge) |
| $\mathrm{opt}$ | kleinster Zielwert unter $\mathrm{pen} = 0$ |
| $A^{*}_{\mathrm{roh}}$, $A^{*}$ | Untergrenze und ihr nicht negativer Teil, $A^{*} = \max(0, A^{*}_{\mathrm{roh}})$ |
| $S$ | Skala: größter Koeffizient der Zielfunktion (unabhängige Menge $w_{\max}$, Bisektion $\max(\Delta, 2)$, Rucksack $v_{\max}$) |
| $\Delta$ | größter Grad des Graphen (größte Zahl von Kanten an einem Knoten) |
| $w_i$, $n$ | Gewicht des Knotens bzw. Gegenstands $i$; Zahl der Knoten bzw. Gegenstände |
| $C$, $W$, $y_j$, $c_j$ | Rucksack: Budget, Gesamtgewicht, Schlupfbits und ihre Koeffizienten |
| $k$ | Gewichtseinheit: Gewichte und Budget werden mit $k$ multipliziert |
| $m(x)$, $x'$ | Reparaturargument: Zahl der Reparaturschritte und der dabei erreichte zulässige Zustand |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/strafgewicht-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown("**Energie.** Gesucht ist ein Zustand x ∈ {0,1}ⁿ mit kleinstem Zielwert f(x) unter der Bedingung pen(x) = 0. Mit Strafgewicht A ≥ 0 wird daraus")
    st.markdown("$$E(x) = f(x) + A \\cdot \\mathrm{pen}(x)$$")
    st.markdown("**Untergrenze.** Sei opt der kleinste Zielwert unter pen = 0. Dann ist")
    st.markdown("$$A^{*}_{\\mathrm{roh}} = \\max_{x:\\ \\mathrm{pen}(x) > 0} \\frac{\\mathrm{opt} - f(x)}{\\mathrm{pen}(x)}, \\qquad A^{*} = \\max(0,\\ A^{*}_{\\mathrm{roh}})$$")
    st.markdown("Für A ≥ 0 sind alle Grundzustände zulässig und optimal genau dann, wenn A > A\\*roh: Ein unzulässiger Zustand x hat genau dann eine kleinere oder gleiche Energie als der beste zulässige, wenn f(x) + A·pen(x) ≤ opt, also A ≤ (opt − f(x)) ÷ pen(x). "
                "Bei A = A\\*roh > 0 gibt es einen Gleichstand mit einem unzulässigen Grundzustand, darunter gewinnt Unzulässiges; bei A\\*roh = 0 genügt jedes A > 0 (bei A = 0 Gleichstand); bei A\\*roh < 0 jedes A ≥ 0.")
    st.markdown("**Die drei Aufgaben.** Unabhängige Menge: Zielwert minus Gewichtssumme, Strafe = Zahl der gewählten Kanten. Bisektion: Zielwert = Zahl der Schnittkanten, Strafe quadratisch in der Abweichung von der halben Knotenzahl:")
    st.markdown("$$f(x) = -\\sum_i w_i x_i, \\quad \\mathrm{pen}(x) = \\sum_{\\{i,j\\} \\in E} x_i x_j \\qquad\\text{bzw.}\\qquad \\mathrm{pen}(x) = \\Bigl(\\sum_i x_i - \\tfrac{n}{2}\\Bigr)^{2}$$")
    st.markdown("**Rucksack.** Mit Schlupfbits y (Koeffizienten c) ist die Strafe quadratisch in der Abweichung von der Gleichung; minimiert über y bleibt (W − C)² für ein Gesamtgewicht W über dem Budget C:")
    st.markdown("$$\\mathrm{pen}(x) = \\min_{y}\\ \\Bigl(\\sum_i w_i x_i + \\sum_j c_j y_j - C\\Bigr)^{2}$$")
    st.markdown("Werden alle Gewichte und das Budget mit k multipliziert, wird die Strafe mit k² multipliziert, und es gilt")
    st.markdown("$$A^{*}(k) = \\frac{A^{*}(1)}{k^{2}}$$")
    st.markdown("**Reparaturargument: A\\*roh ≤ S für die drei Aufgaben.** Zu jedem unzulässigen Zustand x gibt es einen zulässigen Zustand x′, der mit m(x) ≤ pen(x) Reparaturschritten erreicht wird und dessen Zielwert je Schritt um höchstens S schlechter ist. Dann gilt")
    st.markdown("$$\\mathrm{opt} - f(x) \\le f(x') - f(x) \\le S \\cdot m(x), \\qquad \\frac{\\mathrm{opt} - f(x)}{\\mathrm{pen}(x)} \\le \\frac{S\\, m(x)}{\\mathrm{pen}(x)} \\le S$$")
    st.markdown(
        "Unabhängige Menge: je verletzter Kante einen Endknoten entfernen (pen = Zahl der verletzten Kanten, jeder Schritt kostet höchstens w_max). Bisektion: bei Abweichung d von der halben Knotenzahl d Knoten umlegen "
        "(pen = d², m = d ≤ d²; jeder Wechsel ändert die Schnittkantenzahl um höchstens den größten Grad Δ ≤ max(Δ, 2) = S). Rucksack mit ganzzahligen Gewichten ≥ 1: bei Überschuss d höchstens d Gegenstände entfernen "
        "(pen = d², jeder Schritt kostet höchstens v_max). Also genügt für diese drei Aufgabenfamilien jedes A > S, auch 1,5 S und 2 S; bei der ungewichteten unabhängigen Menge ist die Schranke scharf (A* = S, Handbeispiel D). "
        "Für andere Aufgaben, Strafterme und Skalen folgt daraus nichts; die hinreichenden Schranken aus der Literatur (Lucas 2014) sind nicht scharf."
    )
    st.markdown(
        """
**Literatur** (Lesestufen: T = Teile des Textes gelesen, K = Kurzfassung gelesen, nichts im Volltext):
* A. Lucas, „Ising formulations of many NP problems“, *Frontiers in Physics* 2 (2014), Artikel 5 (Stufe T): hinreichende Bedingungen für das Strafgewicht je Problem; sie sind nicht scharf.
* Alessandroni u. a. 2026, „Scalable Determination of Penalization Weights for Constrained Optimizations on Approximate Solvers“, arXiv:2604.02416 (Stufe K, **vor Veröffentlichung am Original prüfen**): die für Gibbs-Löser beste Gewichtswahl im Voraus zu bestimmen ist schwer; A* ist etwas anderes (die Untergrenze für die Zustände kleinster Energie).
* Ayodele, „Penalty Weights in QUBO Formulations: Permutation Problems“, EvoCOP 2022, arXiv:2206.11040 (Stufe K): zu kleines A liefert unzulässige Ergebnisse, zu großes A langsame Konvergenz der Löser.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
