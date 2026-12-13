"""Verdikte (reine Funktionen, exakte Brüche) und die Auswertung einer Einstellung.

Jedes Verdikt der App ist `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`. Dahinter steht je eine Codefunktion
(`code_*`), die nur den Fall bestimmt und in tests/test_verdicts.py gegen die Aufzählung der Grundzustände geprüft wird.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import qsg_constants as C
import qsg_probleme as P
import qsg_rules as R
import qsg_slack as SL
import qsg_threshold as T


# --------------------------------------------------------------------------------------------- Zahlenschreibweise
def zahl(x, stellen: int = 3) -> str:
    """Dezimalzahl mit Komma; ein Bruch, der sich nicht in `stellen` Stellen schreiben lässt, steht als „1/9 ≈ 0,111“ (exakt dabei)."""
    x = Fraction(x)
    gerundet = f"{float(x):.{stellen}f}"
    if "." in gerundet:
        gerundet = gerundet.rstrip("0").rstrip(".")
    exakt = Fraction(gerundet) == x
    s = gerundet.replace(".", ",")
    return s if exakt else f"{x.numerator}/{x.denominator} ≈ {s}"


def zahl_kurz(x, stellen: int = 3) -> str:
    """Wie `zahl`, aber ohne den Bruch (nur gerundet)."""
    s = f"{float(Fraction(x)):.{stellen}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(".", ",")


def anteil(x: float) -> str:
    """Anteil mit drei Nachkommastellen und Komma (0,004; 1,000)."""
    return f"{x:.3f}".replace(".", ",")


def dez2(x: float) -> str:
    """Zahl mit zwei Nachkommastellen und Komma (26,67)."""
    return f"{x:.2f}".replace(".", ",")


def pl(n: int, einzahl: str, mehrzahl: str) -> str:
    return f"{n} {einzahl if n == 1 else mehrzahl}"


def f_etikett(F) -> str:
    """F des Faktor-2-Gitters als Text: 1/16, 1/2, 1, 32."""
    fr = Fraction(F).limit_denominator(64)
    return f"{fr.numerator}/{fr.denominator}" if fr.denominator > 1 else str(fr.numerator)


# --------------------------------------------------------------------------------------------- Schwelle (Experiment 1 und 2)
def code_threshold(A, a_roh: Fraction | None) -> str:
    """"gut" / "gleichstand" / "unzulaessig" aus A >= 0 und A*roh (None: es gibt keinen unzulässigen Zustand). Exakte Brüche, nie Gleitkomma-Gleichheit."""
    A = Fraction(A)
    if A < 0:
        raise ValueError("A muss >= 0 sein")
    if a_roh is None or A > a_roh:
        return "gut"
    return "gleichstand" if A == a_roh else "unzulaessig"


def verdict_threshold(A, a_roh: Fraction | None, grund: dict | None = None) -> tuple[str, str]:
    """Verdikt zu einem Strafgewicht A. `grund` (optional): Grundzustände aus der Aufzählung (anzahl, unzulaessig)."""
    code = code_threshold(A, a_roh)
    A = Fraction(A)
    zusatz = ""
    if grund is not None:
        zusatz = f" Aufzählung aller Zustände: {pl(grund['anzahl'], 'Grundzustand', 'Grundzustände')}, davon {grund['unzulaessig']} unzulässig."
    if a_roh is None:
        return "success", f"Diese Instanz hat keinen unzulässigen Zustand: jedes A ≥ 0 genügt (A = {zahl(A)}).{zusatz}"
    if code == "gut":
        if a_roh < 0:
            return "success", (f"Für diese Instanz gilt A* ≤ 0 (A*roh = {zahl(a_roh)}): schon A = 0 genügt; bei A = {zahl(A)} sind alle Grundzustände "
                               f"zulässig und optimal.{zusatz}")
        if a_roh == 0:
            return "success", (f"A* = 0: jedes A > 0 genügt (bei A = 0 gäbe es einen Gleichstand). Bei A = {zahl(A)} sind alle Grundzustände "
                               f"zulässig und optimal.{zusatz}")
        return "success", f"A = {zahl(A)} liegt über A* = {zahl(a_roh)}: alle Grundzustände sind zulässig und optimal.{zusatz}"
    if code == "gleichstand":
        return "warning", (f"A = {zahl(A)} ist genau A* = {zahl(a_roh)}: Gleichstand. Neben den guten Grundzuständen gibt es mindestens einen "
                           f"unzulässigen mit derselben Energie; ein Suchverfahren darf ihn als Ergebnis liefern.{zusatz}")
    return "error", (f"A = {zahl(A)} liegt unter A* = {zahl(a_roh)}: jeder Grundzustand ist unzulässig (ein unzulässiger Zustand hat eine "
                     f"kleinere Energie als jeder zulässige).{zusatz}")


def verdict_rule(R_wert, a_roh: Fraction | None, regel: str) -> tuple[str, str]:
    """Wie `verdict_threshold` für den Wert R einer Faustregel; dazu der Überschuss R ÷ A* (Zähler Regelwert, Nenner A*), nur für A*roh > 0."""
    code = code_threshold(R_wert, a_roh)
    u = R.ueberschuss(R_wert, a_roh)
    if code == "gut":
        satz = f"{regel} (= {zahl_kurz(R_wert)}) liegt über A* für diese Instanz"
        satz += f"; Überschuss R ÷ A* = {zahl_kurz(u, 2)}." if u is not None else " (A* ist höchstens 0)."
        return "success", satz
    if code == "gleichstand":
        return "warning", f"{regel} (= {zahl_kurz(R_wert)}) ist genau A* für diese Instanz: Gleichstand, nicht genug."
    return "error", f"{regel} (= {zahl_kurz(R_wert)}) liegt unter A* = {zahl(a_roh)}: der Grundzustand ist unzulässig."


# --------------------------------------------------------------------------------------------- Schlupf (Experiment 3)
def code_slack(g: int, n_opt: int, A, a_roh: Fraction | None) -> str:
    """"nicht_definiert" (A <= A*: Grundzustände sind nicht alle zu optimalen Auswahlen gehörig), "gleich" (g = n_opt), "mehr" (g > n_opt), "zaehlfehler" (g < n_opt)."""
    if a_roh is not None and Fraction(A) <= a_roh:
        return "nicht_definiert"
    if g == n_opt:
        return "gleich"
    return "mehr" if g > n_opt else "zaehlfehler"


def verdict_slack(vielf: dict, A, a_roh: Fraction | None) -> tuple[str, str]:
    """Verdikt über alle drei Kodierungen: Zahl der Grundzustände g gegen Zahl optimaler Auswahlen (A > A* vorausgesetzt)."""
    teile = []
    mehr = []
    for k in SL.KODIERUNGEN:
        v = vielf[k]
        c = code_slack(v["g"], v["n_opt"], A, a_roh)
        if c == "nicht_definiert":
            return "info", "A ≤ A*: dann gehören nicht alle Grundzustände zu optimalen Auswahlen, die Zählung ist nicht definiert."
        if c == "zaehlfehler":
            raise ValueError("weniger Grundzustände als optimale Auswahlen")
        teile.append(f"{k}: {pl(v['g'], 'Grundzustand', 'Grundzustände')} bei {v['n_opt']} optimal{'er Auswahl' if v['n_opt'] == 1 else 'en Auswahlen'} (Schlupf-Vielfachheit {zahl_kurz(Fraction(v['g'], v['n_opt']), 2)})")
        if c == "mehr":
            mehr.append(k)
    A_stern = "A* ist in allen drei Kodierungen gleich"
    if mehr:
        return "warning", f"{A_stern}; mehr Grundzustände als optimale Auswahlen: {', '.join(mehr)}. " + "; ".join(teile) + "."
    return "success", f"{A_stern}; in allen drei Kodierungen genau ein Grundzustand je optimaler Auswahl. " + "; ".join(teile) + "."


# --------------------------------------------------------------------------------------------- Suchkosten (Experiment 4)
def code_search(p_klein: float, se_klein: float, p_gross: float, se_gross: float, loesbar: float = 0.5, klein: float = 0.10) -> str:
    """Anteil zulässig und optimal je Instanz (Mittel über Instanzen mit Standardfehler) bei kleinem gegen großem A.
    "nicht_auswertbar" (beide Anteile unter `loesbar`), "kein_unterschied" (Änderung höchstens 2 kombinierte Standardfehler), sonst "faellt"/"steigt",
    bei einer Änderung unter `klein` "klein_faellt"/"klein_steigt"."""
    if max(p_klein, p_gross) < loesbar:
        return "nicht_auswertbar"
    d = p_gross - p_klein
    if abs(d) <= 2 * math.hypot(se_klein, se_gross):
        return "kein_unterschied"
    return ("klein_" if abs(d) < klein else "") + ("faellt" if d < 0 else "steigt")


SUCH_TEXTE = {
    "nicht_auswertbar": ("info", "nicht auswertbar: schon bei kleinem A liegen beide Anteile unter 0,5"),
    "kein_unterschied": ("success", "kein erkennbarer Unterschied (Änderung höchstens zwei kombinierte Standardfehler)"),
    "klein_faellt": ("info", "fällt wenig (unter 0,10, mehr als zwei kombinierte Standardfehler)"),
    "klein_steigt": ("info", "steigt wenig (unter 0,10, mehr als zwei kombinierte Standardfehler)"),
    "faellt": ("error", "fällt (mindestens 0,10, mehr als zwei kombinierte Standardfehler)"),
    "steigt": ("success", "steigt (mindestens 0,10, mehr als zwei kombinierte Standardfehler)"),
}


def verdict_search(name: str, p_klein, se_klein, p_gross, se_gross, f_klein: str, f_gross: str) -> tuple[str, str]:
    c = code_search(p_klein, se_klein, p_gross, se_gross)
    art, wort = SUCH_TEXTE[c]
    return art, (f"{name}: Anteil zulässig und optimal {anteil(p_klein)} (bei A = {f_klein} A*) → {anteil(p_gross)} (bei A = {f_gross} A*), "
                 f"Standardfehler {anteil(se_klein)} und {anteil(se_gross)}: {wort}.")


# --------------------------------------------------------------------------------------------- Rauschen (Experiment 5)
def code_noise(zeilen: list[tuple]) -> tuple[str, str | None, bool]:
    """zeilen: (F, ok_sauber, Treffer, Standardfehler), aufsteigend in F. Rückgabe (Fenster-Code, Wirkung von F, Treffer ≥ 0,95 nur bei unsauberem Grundzustand).
    Fenster-Code: "kein_sauberer_bereich" (kein F mit ok_sauber ≥ 0,99), "fenster" (bester Treffer bei sauberem Grundzustand ≥ 0,95),
    "kein_fenster" (≥ 0,5), "rauschen_dominiert" (sonst). Wirkung: Abstand bester Treffer minus Treffer beim größten F: ≤ 2 kombinierte
    Standardfehler "kein_einfluss", ≥ 0,20 "schadet_deutlich", sonst "schadet_schwach"."""
    sauber = [z for z in zeilen if z[1] >= 0.99]
    if not sauber:
        return "kein_sauberer_bereich", None, False
    best, letzte = max(sauber, key=lambda z: z[2]), zeilen[-1]
    unsauber_hoch = any(z[1] < 0.99 and z[2] >= 0.95 for z in zeilen)
    code = "fenster" if best[2] >= 0.95 else ("kein_fenster" if best[2] >= 0.5 else "rauschen_dominiert")
    d = best[2] - letzte[2]
    wirkung = "kein_einfluss" if d <= 2 * math.hypot(best[3], letzte[3]) else ("schadet_deutlich" if d >= 0.20 else "schadet_schwach")
    return code, wirkung, unsauber_hoch


def verdict_noise(zeilen: list[tuple], pegel: str = "cmax") -> tuple[str, str]:
    """Verdikt zu den Rauschzeilen. `pegel`: "cmax" (Rauschpegel σ·c_max, c_max wächst mit A; der Text sagt es) oder "S" (fester Pegel σ·S)."""
    code, wirkung, unsauber = code_noise(zeilen)
    if code == "kein_sauberer_bereich":
        return "info", "Kein Rasterpunkt von F hat im rauschfreien Fall nur gute Grundzustände (ok_sauber ≥ 0,99): kein Urteil über ein Fenster."
    best = max((z for z in zeilen if z[1] >= 0.99), key=lambda z: z[2])
    letzte = zeilen[-1]
    kopf = {
        "fenster": f"Ein Rasterpunkt mit Treffer ≥ 0,95 bei sauberem Grundzustand (F = {f_etikett(best[0])}: {anteil(best[2])}).",
        "kein_fenster": f"Kein Rasterpunkt mit Treffer ≥ 0,95 bei sauberem Grundzustand; der beste ist F = {f_etikett(best[0])} mit {anteil(best[2])}.",
        "rauschen_dominiert": f"Das Rauschen dominiert: der beste Treffer bei sauberem Grundzustand ist nur {anteil(best[2])} (F = {f_etikett(best[0])}).",
    }[code]
    w = {
        "kein_einfluss": f" Größeres F ändert den Treffer nicht erkennbar (F = {f_etikett(letzte[0])}: {anteil(letzte[2])}).",
        "schadet_schwach": f" Größeres F senkt den Treffer um weniger als 0,20 (F = {f_etikett(letzte[0])}: {anteil(letzte[2])}).",
        "schadet_deutlich": f" Größeres F schadet deutlich (F = {f_etikett(letzte[0])}: {anteil(letzte[2])}).",
    }[wirkung]
    if pegel == "cmax" and wirkung != "kein_einfluss":
        w += " Bei dieser Normierung (Pegel σ·c_max) wächst der absolute Pegel mit A."
    h = " Treffer ≥ 0,95 gibt es nur dort, wo der rauschfreie Grundzustand nicht sauber ist (Rauschen kippt Gleichstände)." if unsauber else ""
    art = {"fenster": "success", "kein_fenster": "info", "rauschen_dominiert": "error"}[code]
    return art, kopf + w + h


# --------------------------------------------------------------------------------------------- Einstellungen und Auswertung
@dataclass(frozen=True)
class Settings:
    problem: str = C.DEFAULT_PROBLEM
    n_mis: int = C.DEFAULT_N_MIS
    n_bis: int = C.DEFAULT_N_BIS
    n_knap: int = C.DEFAULT_N_KNAP
    grad: int = C.DEFAULT_GRAD
    einheit: int = 1
    seed: int = C.DEFAULT_SEED
    a_faktor: str = C.DEFAULT_A_FAKTOR
    slack_quelle: str = C.DEFAULT_SLACK_QUELLE
    slack_anteil: str = C.DEFAULT_SLACK_ANTEIL
    slack_seed: int = C.DEFAULT_SLACK_SEED
    slack_a_faktor: str = C.DEFAULT_SLACK_A_FAKTOR
    such_problem: str = C.SUCH_PROBLEME[0]
    noise_problem: str = C.NOISE_PROBLEME[0]
    noise_modell: str = "QUBO"
    noise_sigma: str = "0.03"


def instanz(s: Settings) -> P.Problem:
    if s.problem in P.HAND:
        return P.HAND[s.problem]
    kind = C.PROBLEM_KIND[s.problem]
    if kind == "mis":
        return P.make_problem("mis", s.n_mis, s.grad, s.seed, gewichtet=C.PROBLEM_GEWICHTET[s.problem])
    if kind == "bis":
        return P.make_problem("bis", s.n_bis, s.grad, s.seed)
    return P.make_problem("knap", s.n_knap, seed=s.seed, einheit=s.einheit)


def a_aus_faktor(faktor: str, a_roh: Fraction | None, S) -> tuple[Fraction, str]:
    """A = Faktor · A*, falls A* > 0; sonst Faktor · S (S = Skala). Rückgabe (A, Bezug)."""
    f = Fraction(faktor)
    if a_roh is not None and a_roh > 0:
        return f * a_roh, "A*"
    return f * Fraction(S), "S"


def analyse(s: Settings) -> dict:
    """Exp. 1 und 2 für die Instanz der Einstellung: A*, gewähltes A, Verdikt, Regeltabelle, (n <= 20) Grundzustände aus der Aufzählung."""
    p = instanz(s)
    a = T.analyse(p)
    A, bezug = a_aus_faktor(s.a_faktor, a["a_roh"], p.skala())
    grund = P.grundzustaende(p, A) if p.n <= C.ENUM_MAX else None
    regeln = R.regelwerte(p)
    return {"p": p, "opt": a["opt"], "stufen": a["stufen"], "a_roh": a["a_roh"], "a_stern": a["a_stern"], "bestimmend": a["bestimmend"], "A": A,
            "bezug": bezug, "grund": grund, "verdikt": verdict_threshold(A, a["a_roh"], grund),
            "regeln": {r: (w, verdict_rule(w, a["a_roh"], r)) for r, w in regeln.items()}}


def verdict_abstimmung(name: str, p_fest, se_fest, p_abg, se_abg, f: str) -> tuple[str, str]:
    """Was bringt neues Abstimmen der Suchparameter bei großem A? Gleiche Regel wie `code_search`, aber ohne die Bedingung „auswertbar“ (die Aussage ist hier der Vergleich)."""
    c = code_search(p_fest, se_fest, p_abg, se_abg, loesbar=0.0)
    art, wort = SUCH_TEXTE[c]
    return art, (f"{name}: Anteil zulässig und optimal {anteil(p_fest)} (Einstellung fest, bei A = 2 A* abgestimmt) → {anteil(p_abg)} "
                 f"(neu abgestimmt) bei A = {f} A*, Standardfehler {anteil(se_fest)} und {anteil(se_abg)}: {wort}.")


# --------------------------------------------------------------------------------------------- Schlupf-Instanz (Experiment 3)
def slack_instanz(s: Settings) -> P.Problem:
    if s.slack_quelle == C.SLACK_QUELLEN[0]:
        return P.HAND[C.HAND_NAMEN[2]]
    return SL.make_klein(float(s.slack_anteil), s.slack_seed)


def analyse_slack(s: Settings) -> dict:
    p = slack_instanz(s)
    a = T.analyse(p)
    A, bezug = a_aus_faktor(s.slack_a_faktor, a["a_roh"], p.skala())
    vielf = SL.vielfachheit_alle(p)
    return {"p": p, "a_roh": a["a_roh"], "A": A, "bezug": bezug, "vielf": vielf, "verdikt": verdict_slack(vielf, A, a["a_roh"])}


def zustandstabelle(p: P.Problem, werte_a: list[Fraction]) -> list[dict]:
    """Alle 2^n Zustände einer kleinen Instanz (n <= 6) mit Zielwert f, Strafstufe pen und Energie f + A·pen für jedes A in `werte_a`; Auswahl 1-basiert, sortiert nach f."""
    zeilen = []
    for m in range(1 << p.n):
        x = [(m >> i) & 1 for i in range(p.n)]
        f, pen = P.f_pen(p, x)
        auswahl = "{" + ", ".join(str(i + 1) for i in range(p.n) if x[i]) + "}"
        zeile = {"Auswahl": auswahl if auswahl != "{}" else "{ } (leer)", "Zielwert f": f, "Strafstufe": pen, "zulässig": "ja" if pen == 0 else "nein"}
        for A in werte_a:
            zeile[f"E bei A = {zahl_kurz(A, 2)}"] = zahl_kurz(Fraction(f) + Fraction(A) * pen, 2)
        zeilen.append(zeile)
    return sorted(zeilen, key=lambda z: z["Zielwert f"])


# --------------------------------------------------------------------------------------------- Faustregel und Gewichtseinheit (eingefroren)
FAUST_SCHWELLE_OK = 0.30  # Unterschied der ok(A = S) zwischen den Problemen, ab dem die Probleme „verschieden“ heißen (Entscheidungsregel der Planung)
FAUST_SCHWELLE_UEBERSCHUSS = 3.0  # Verhältnis des größten zum kleinsten Median-Überschuss von A = S


def code_faust(stat: dict) -> str:
    """"verschieden", wenn ok(A = S) um mindestens 0,30 ODER der Median-Überschuss von A = S um mindestens den Faktor 3 zwischen den Problemen auseinanderliegen (Regel der Planung, vorab im Kopf von tools/qsg_make_tables.py), sonst "aehnlich"."""
    oks = [s["ok"]["A = S"] for s in stat.values()]
    ue = [s["ueberschuss"]["A = S"] for s in stat.values() if s["ueberschuss"]["A = S"]]
    if max(oks) - min(oks) >= FAUST_SCHWELLE_OK or max(ue) / min(ue) >= FAUST_SCHWELLE_UEBERSCHUSS:
        return "verschieden"
    return "aehnlich"


def verdict_faust(stat: dict) -> tuple[str, str]:
    oks = {p: s["ok"]["A = S"] for p, s in stat.items()}
    ue = {p: s["ueberschuss"]["A = S"] for p, s in stat.items()}
    if code_faust(stat) == "verschieden":
        return "info", (f"Die Faustregel A = S trifft A* je Problem verschieden: der Anteil, in dem sie über A* liegt, reicht von {anteil(min(oks.values()))} bis {anteil(max(oks.values()))}, "
                        f"der Median von S ÷ A* von {dez2(min(ue.values()))} bis {dez2(max(ue.values()))}. Mit 1,5 S liegt der Anteil überall bei "
                        f"mindestens {anteil(min(s['ok']['A = 1,5 S'] for s in stat.values()))}.")
    return "info", "Die Faustregel A = S trifft A* in allen Problemen ähnlich (Unterschied der Anteile unter 0,30 und Überschüsse im Verhältnis unter 3)."


def code_skala(sk: dict) -> str:
    """"einheit" (ok(¼ v_max) steigt von k = 1 auf k = 4 um mindestens 0,25 und A*(k) = A*(1) ÷ k² gilt), sonst "offen"."""
    ok = sk["je_k"]
    return "einheit" if ok["4"]["ok_viertel_vmax"] - ok["1"]["ok_viertel_vmax"] >= 0.25 and sk["urteil"] == "erklaert" else "offen"


def verdict_skala(sk: dict) -> tuple[str, str]:
    ok = sk["je_k"]
    if code_skala(sk) == "einheit":
        return "info", (f"Die Strafe ist ein Quadrat in Gewichtseinheiten: werden alle Gewichte und das Budget mit k multipliziert, gilt A*(k) = A*(1) ÷ k² (in jeder der {sk['instanzen']} Instanzen exakt). "
                        f"Darum ist „A = ¼ v_max“ nicht skaleninvariant: der Anteil mit A über A* steigt von {anteil(ok['1']['ok_viertel_vmax'])} (k = 1) auf {anteil(ok['4']['ok_viertel_vmax'])} (k = 4).")
    return "warning", "Die Einheit erklärt den Unterschied in dieser Messung nicht."
