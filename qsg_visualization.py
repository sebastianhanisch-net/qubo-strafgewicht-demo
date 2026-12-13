"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben; jede Abbildung kommt mit eigenem `key=`
in die App. Kategorienachsen bekommen Text-Beschriftungen, damit Plotly keine lineare Achse anlegt."""

from __future__ import annotations

from fractions import Fraction

import plotly.graph_objects as go

import qsg_constants as C
from qsg_evaluation import f_etikett


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def punkt_klasse(opt: int, f: int, k: int, A: Fraction) -> str:
    """Lage des besten Zustands der Strafstufe k (Zielwert f) gegen den besten zulässigen (opt) bei Strafgewicht A: "gut" (Energie über opt), "gleich", "schlecht"."""
    e = Fraction(f) + Fraction(A) * k
    return "gut" if e > opt else ("gleich" if e == opt else "schlecht")


def build_schwelle(opt: int, stufen: dict, A: Fraction, a_roh: Fraction | None):
    """Punktwolke: je Strafstufe k der kleinste Zielwert f (Punkt), dazu der beste zulässige Zustand (Raute, Stufe 0). Die Gerade E = opt, also f = opt − A·k, trennt:
    Punkte darüber haben eine größere Energie als der beste zulässige Zustand (gut), Punkte auf oder unter ihr nicht. Gestrichelt: die Gerade für A = A*."""
    ks = sorted(stufen)
    xmax = max(ks) if ks else 1
    fs = [stufen[k] for k in ks] + [opt]
    lo, hi = min(fs), max(fs)
    rand = max(1.0, 0.08 * (hi - lo))
    farbe = {"gut": C.COLOR_GOOD, "gleich": "#c98a00", "schlecht": C.COLOR_BAD}
    klassen = [punkt_klasse(opt, stufen[k], k, A) for k in ks]
    fig = go.Figure()
    xs = [0, xmax * 1.05]
    fig.add_trace(go.Scatter(x=xs, y=[opt - float(A) * x for x in xs], mode="lines", line=dict(color=C.COLOR_LINE, width=3), name=f"Gerade für A = {float(A):.3g}",
                             hoverinfo="skip"))
    if a_roh is not None and a_roh > 0:
        fig.add_trace(go.Scatter(x=xs, y=[opt - float(a_roh) * x for x in xs], mode="lines", line=dict(color="gray", width=2, dash="dash"),
                                 name=f"Gerade für A = A* = {float(a_roh):.3g}", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ks, y=[stufen[k] for k in ks], mode="markers", marker=dict(size=9, color=[farbe[c] for c in klassen], line=dict(width=1, color="white")),
                             name="beste Zustände je Strafstufe", customdata=klassen,
                             hovertemplate="Strafstufe %{x}: kleinster Zielwert %{y} (%{customdata})<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0], y=[opt], mode="markers", marker=dict(size=13, symbol="diamond", color="black"), name="bester zulässiger Zustand",
                             hovertemplate="zulässig: Zielwert %{y}<extra></extra>"))
    fig.update_xaxes(title_text="Strafstufe pen (0 = zulässig)", range=[-0.03 * xmax, xmax * 1.05])
    fig.update_yaxes(title_text="Zielwert f", range=[lo - rand, hi + rand])
    return _base(fig)


def build_faust(stat_je_problem: dict):
    """Gruppierte Balken: Anteil der Instanzen, bei denen die Regel über A* liegt (ok), je Problem und Regel."""
    regeln = ("A = S", "A = 1,5 S", "A = 2 S")
    farben = ("#e6a23c", C.COLOR_LINE, C.COLOR_GOOD)
    fig = go.Figure()
    probleme = list(stat_je_problem)
    for r, farbe in zip(regeln, farben):
        fig.add_trace(go.Bar(x=probleme, y=[stat_je_problem[p]["ok"][r] for p in probleme], name=r, marker_color=farbe,
                             hovertemplate="%{x}: %{y:.3f}<extra>" + r + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Anteil der Instanzen mit Regelwert > A*", range=[0, 1.05])
    return _base(fig)


_SUCH_REIHEN = (
    ("sa", "abgestimmt", "Annealing, neu abgestimmt", C.COLOR_GOOD, "solid"),
    ("sa", "fest", "Annealing, feste Faktoren (bei 2 A* abgestimmt)", C.COLOR_BAD, "solid"),
    ("sa", "Standard", "Annealing, Standard (Strohmann)", C.COLOR_OTHER, "dot"),
    ("tabu", "fest", "Tabu, Dauer fest", C.COLOR_LINE, "dash"),
    ("tabu", "abgestimmt", "Tabu, Dauer neu abgestimmt", "#8e6bbf", "dash"),
)
SUCH_F = ("1.05", "1.5", "2", "5", "20", "100")


def build_suche(d: dict):
    """Anteil zulässig und optimal je Faktor f = A ÷ max(A*, 0,25) (Mittel über 12 Instanzen, Fehlerbalken = Standardfehler)."""
    fig = go.Figure()
    labels = [f.replace(".", ",") for f in SUCH_F]
    for algo, var, name, farbe, dash in _SUCH_REIHEN:
        zs = [next(z for z in d["zeilen"] if z["spec"] == f"f={f}" and z["algo"] == algo and z["variante"] == var) for f in SUCH_F]
        fig.add_trace(go.Scatter(x=labels, y=[z["p"] for z in zs], error_y=dict(type="data", array=[z["se"] for z in zs], visible=True), mode="lines+markers", name=name,
                                 line=dict(color=farbe, dash=dash, width=2), hovertemplate="A = %{x} A*: %{y:.3f}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="A in Vielfachen von A* (mindestens 0,25)", type="category")
    fig.update_yaxes(title_text="Anteil zulässig und optimal", range=[-0.05, 1.1])
    return _base(fig)


def build_rauschen(zeilen: list[tuple], zeilen_fest: list[tuple] | None = None):
    """Treffer (Grundzustand der verrauschten Aufgabe zulässig und optimal) gegen F = A ÷ S; gestrichelt der Anteil ohne Rauschen (ok_sauber).
    `zeilen_fest` (optional): Gegenprobe mit festem Pegel σ·S statt σ·c_max."""
    labels = [f_etikett(z[0]) for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=[z[2] for z in zeilen], error_y=dict(type="data", array=[z[3] for z in zeilen], visible=True), mode="lines+markers",
                             name="Treffer, Pegel σ·c_max (wächst mit A)", line=dict(color=C.COLOR_BAD, width=3), hovertemplate="F = %{x}: %{y:.3f}<extra>Treffer, σ·c_max</extra>"))
    if zeilen_fest is not None:
        fig.add_trace(go.Scatter(x=labels, y=[z[2] for z in zeilen_fest], error_y=dict(type="data", array=[z[3] for z in zeilen_fest], visible=True), mode="lines+markers",
                                 name="Treffer, fester Pegel σ·S (Gegenprobe)", line=dict(color=C.COLOR_LINE, width=3), hovertemplate="F = %{x}: %{y:.3f}<extra>Treffer, σ·S</extra>"))
    fig.add_trace(go.Scatter(x=labels, y=[z[1] for z in zeilen], mode="lines+markers", name="ohne Rauschen (sauber)", line=dict(color=C.COLOR_GOOD, width=2, dash="dash"),
                             hovertemplate="F = %{x}: %{y:.3f}<extra>ohne Rauschen</extra>"))
    fig.update_xaxes(title_text="F = A ÷ S (Faktor-2-Gitter)", type="category")
    fig.update_yaxes(title_text="Anteil", range=[-0.05, 1.1])
    return _base(fig)


def build_schlupf(vielf: dict):
    """Je Kodierung: Zahl optimaler Auswahlen gegen Zahl der Grundzustände."""
    kod = list(vielf)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=kod, y=[vielf[k]["n_opt"] for k in kod], name="optimale Auswahlen", marker_color=C.COLOR_LINE))
    fig.add_trace(go.Bar(x=kod, y=[vielf[k]["g"] for k in kod], name="Grundzustände", marker_color=C.COLOR_BAD))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Anzahl")
    return _base(fig, 300)
