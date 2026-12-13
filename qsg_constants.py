"""Konstanten: Regler-Grenzen, Namen, Farben, Messraster (alles, was Messwerkzeuge und App gemeinsam brauchen) und Voreinstellungen."""

from __future__ import annotations

# --- Probleme
MIS_G = "Unabhängige Menge, gewichtet (Zufallsinstanz)"
MIS_U = "Unabhängige Menge, ungewichtet (Zufallsinstanz)"
BIS = "Bisektion (Zufallsinstanz)"
KNAP = "Rucksack (Zufallsinstanz)"
ZUFALLS_PROBLEME = (MIS_G, MIS_U, BIS, KNAP)
PROBLEM_KIND = {MIS_G: "mis", MIS_U: "mis", BIS: "bis", KNAP: "knap"}
PROBLEM_GEWICHTET = {MIS_G: True, MIS_U: False}
HAND_NAMEN = (
    "Pfad mit drei Knoten (Handbeispiel A)",
    "Zwei Dreiecke mit Brücke (Handbeispiel B)",
    "Rucksack mit vier Gegenständen (Handbeispiel C)",
    "Eine Kante, ungewichtet (Handbeispiel D)",
    "Zwei getrennte Kanten (Handbeispiel E)",
)
PROBLEME = ZUFALLS_PROBLEME + HAND_NAMEN
DEFAULT_PROBLEM = MIS_G

# --- Regler der Instanz
ENUM_MAX = 20  # Aufzählung aller 2^n Zustände live nur bis hierher (gemessen: 0,13 s warm, 0,3 s kalt für n = 20)
N_MIS_MIN, N_MIS_MAX, DEFAULT_N_MIS = 6, 20, 12
N_BIS_MIN, N_BIS_MAX, DEFAULT_N_BIS = 6, 20, 12
N_KNAP_MIN, N_KNAP_MAX, DEFAULT_N_KNAP = 4, 20, 10
GRAD_MIN, GRAD_MAX, DEFAULT_GRAD = 1, 8, 3
EINHEIT_MIN, EINHEIT_MAX = 1, 4
SEED_MAX, DEFAULT_SEED = 999999, 35

# --- Strafgewicht: A als Vielfaches von A* (bei A* <= 0 der Skala S)
A_FAKTOREN = ("0", "1/4", "1/2", "3/4", "9/10", "1", "11/10", "3/2", "2", "3", "5", "10", "20")
DEFAULT_A_FAKTOR = "2"

# --- Schlupf (Experiment 3): Instanzquelle, Budgetanteil, eigenes A (Vielfaches von A* der Schlupf-Instanz)
SLACK_QUELLEN = ("Handbeispiel C (Rucksack mit vier Gegenständen)", "Zufallsinstanz mit 8 Gegenständen")
DEFAULT_SLACK_QUELLE = SLACK_QUELLEN[0]
SLACK_ANTEILE = ("0.3", "0.5", "0.7")
DEFAULT_SLACK_ANTEIL = "0.5"
DEFAULT_SLACK_SEED = 7
SLACK_A_FAKTOREN = ("0", "1/2", "1", "3/2", "2", "3")
DEFAULT_SLACK_A_FAKTOR = "3/2"

# --- eingefrorene Tabellen (Experimente 4 und 5)
SUCH_PROBLEME = ("Unabhängige Menge (n = 40)", "Bisektion (n = 24)", "Rucksack (n = 20)")
SUCH_KEY = {SUCH_PROBLEME[0]: "mis", SUCH_PROBLEME[1]: "bisect", SUCH_PROBLEME[2]: "knap"}
NOISE_PROBLEME = ("Gewichtete unabhängige Menge (n = 14)", "Bisektion (n = 14)")
NOISE_KEY = {NOISE_PROBLEME[0]: "mis", NOISE_PROBLEME[1]: "bis"}
NOISE_MODELLE = ("QUBO", "Ising")
NOISE_SIGMAS = ("0.01", "0.03")

# --- Messdesign (Mess-Seeds ab 100000, Abstimm-Seeds ab 9000; Entscheidungsregeln stehen im Kopf der Messwerkzeuge)
MESS_SEED0 = 100000
TUNE_SEED0 = 9000

COLOR_GOOD = "#2F6B65"
COLOR_BAD = "#b3412e"
COLOR_LINE = "#4c78a8"
COLOR_OTHER = "rgba(150,150,150,0.65)"

# --- Voreinstellungen. Jede enthält nur die Abweichungen vom Standard (Schlüssel = Felder von `qsg_evaluation.Settings`); `qsg_presets.apply_preset`
# setzt alle sichtbaren Regler (fehlende auf den Standard). Zufalls-Seeds: `tools/qsg_finde_seeds.py` (Kriterien vorab im Kopf), geprüft in tests/test_presets.py.
PRESET_STANDARD = "Standardfall: gewichtete Menge, A = 2 A*"
PRESET_PFAD_UNTER = "Pfad: A unter A*, Unzulässiges gewinnt"
PRESET_PFAD_GLEICH = "Pfad: A genau A*, Gleichstand"
PRESET_PFAD_GUT = "Pfad: A über A*, alles gut"
PRESET_KANTE = "Kante: A = S ist nur ein Gleichstand"
PRESET_GETRENNT = "Getrennte Kanten: A* = 0"
PRESET_MENGE_U = "Ungewichtete Menge: A = S reicht nicht"
PRESET_BISEKTION = "Bisektion: A = S weit über A*"
PRESET_EINHEIT = "Rucksack: Gewichtseinheit 4"
PRESET_SCHLUPF = "Schlupf: unär hat mehr Grundzustände"
PRESET_SUCHE_MIS = "Suchkosten: unabhängige Menge"
PRESET_SUCHE_BIS = "Suchkosten: Bisektion"
PRESET_RAUSCH_MIS = "Rauschen: Menge, QUBO"
PRESET_RAUSCH_BIS = "Rauschen: Bisektion, QUBO"

PRESETS: dict = {
    PRESET_STANDARD: {},
    PRESET_PFAD_UNTER: {"problem": HAND_NAMEN[0], "a_faktor": "3/4"},
    PRESET_PFAD_GLEICH: {"problem": HAND_NAMEN[0], "a_faktor": "1"},
    PRESET_PFAD_GUT: {"problem": HAND_NAMEN[0], "a_faktor": "3/2"},
    PRESET_KANTE: {"problem": HAND_NAMEN[3], "a_faktor": "1"},
    PRESET_GETRENNT: {"problem": HAND_NAMEN[4], "a_faktor": "1/4"},
    PRESET_MENGE_U: {"problem": MIS_U, "seed": 1, "a_faktor": "1"},
    PRESET_BISEKTION: {"problem": BIS, "seed": 32, "a_faktor": "5"},
    PRESET_EINHEIT: {"problem": KNAP, "n_knap": 10, "seed": 5, "einheit": 4},
    PRESET_SCHLUPF: {"problem": HAND_NAMEN[2], "a_faktor": "3/2", "slack_quelle": SLACK_QUELLEN[0], "slack_a_faktor": "3/2"},
    PRESET_SUCHE_MIS: {"a_faktor": "20", "such_problem": SUCH_PROBLEME[0]},
    PRESET_SUCHE_BIS: {"problem": BIS, "a_faktor": "20", "such_problem": SUCH_PROBLEME[1]},
    PRESET_RAUSCH_MIS: {"a_faktor": "3/2", "noise_problem": NOISE_PROBLEME[0], "noise_modell": "QUBO", "noise_sigma": "0.03"},
    PRESET_RAUSCH_BIS: {"problem": BIS, "a_faktor": "3/2", "noise_problem": NOISE_PROBLEME[1], "noise_modell": "QUBO", "noise_sigma": "0.03"},
}
PRESET_HELP: dict = {
    PRESET_STANDARD: "Zufällige gewichtete unabhängige Menge mit 12 Knoten, A = 2 A*: alle Grundzustände zulässig und optimal.",
    PRESET_PFAD_UNTER: "Handbeispiel A (Pfad mit Gewichten 3, 4, 3, A* = 2), A = 3/2: der Grundzustand ist unzulässig.",
    PRESET_PFAD_GLEICH: "Handbeispiel A bei A = A* = 2: Gleichstand zwischen {1, 3} und {1, 2, 3}.",
    PRESET_PFAD_GUT: "Handbeispiel A bei A = 3 (1,5 A*): nur noch {1, 3} ist Grundzustand.",
    PRESET_KANTE: "Handbeispiel D: eine Kante, beide Gewichte 1. A = S = 1 ist genau A*: Gleichstand mit einem unzulässigen Grundzustand.",
    PRESET_GETRENNT: "Handbeispiel E (Bisektion, zwei getrennte Kanten): A*roh = 0, jedes A > 0 genügt.",
    PRESET_MENGE_U: "Ungewichtete Zufallsinstanz (Zufalls-Seed 1) mit A* = S = 1: die Regel A = S ergibt nur einen Gleichstand.",
    PRESET_BISEKTION: "Bisektion (Zufalls-Seed 32): A = S ist achtmal so groß wie A*; bei den gemessenen Bisektions-Zufallsinstanzen liegt A = S im Median weit über A* (Experiment 2).",
    PRESET_EINHEIT: "Rucksack (Zufalls-Seed 5) mit Gewichtseinheit 4: alle Gewichte und das Budget mal 4, A* durch 16.",
    PRESET_SCHLUPF: "Handbeispiel C: bei A = 3 gibt es in binärer und begrenzter Kodierung einen, in unärer Kodierung neun Grundzustände.",
    PRESET_SUCHE_MIS: "Suchkosten der unabhängigen Menge (n = 40): bei A = 20 A* bricht Annealing mit festen Temperaturfaktoren zusammen (die Temperatur wächst mit A mit; bei fester absoluter Temperatur nicht), Tabu fällt auf knapp ein Drittel (0,305).",
    PRESET_SUCHE_BIS: "Suchkosten der Bisektion (n = 24): bei A = 20 A* fällt Annealing (auch bei fester absoluter Temperatur), Tabu bleibt bei 1,000.",
    PRESET_RAUSCH_MIS: "Rauschen (Annahme σ = 0,03, bezogen auf den größten Koeffizienten) auf den QUBO-Koeffizienten der gewichteten Menge: es gibt einen Rasterpunkt mit hoher Trefferquote.",
    PRESET_RAUSCH_BIS: "Rauschen (Annahme σ = 0,03, bezogen auf den größten Koeffizienten, der mit A wächst) auf den QUBO-Koeffizienten der Bisektion: das Rauschen dominiert.",
}
