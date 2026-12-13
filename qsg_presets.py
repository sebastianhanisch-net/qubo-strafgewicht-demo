"""Permalink (Begrenzen), Voreinstellungen und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Der Schlüssel jedes Reglers im Session State ist der Feldname in `qsg_evaluation.Settings`. Welche Regler gezeichnet werden, hängt vom Problem ab (`sichtbar`):
Handbeispiele haben keine Größen- und Seed-Regler, die Zufallsprobleme nur ihre eigenen. Ein Regler, der nicht gezeichnet wird, verliert bei Streamlit seinen
Zustand; deshalb schreiben Voreinstellung, Permalink und Adresszeile nur Regler, die in dieser Konfiguration gezeichnet werden (KEPT-Regel)."""

from __future__ import annotations

import random
from dataclasses import dataclass

import streamlit as st

import qsg_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None


SETTING_SPECS = {
    "problem": SettingSpec("p", str, C.DEFAULT_PROBLEM, choices=C.PROBLEME),
    "n_mis": SettingSpec("nm", int, C.DEFAULT_N_MIS, C.N_MIS_MIN, C.N_MIS_MAX),
    "n_bis": SettingSpec("nb", int, C.DEFAULT_N_BIS, C.N_BIS_MIN, C.N_BIS_MAX),
    "n_knap": SettingSpec("nk", int, C.DEFAULT_N_KNAP, C.N_KNAP_MIN, C.N_KNAP_MAX),
    "grad": SettingSpec("g", int, C.DEFAULT_GRAD, C.GRAD_MIN, C.GRAD_MAX),
    "einheit": SettingSpec("e", int, C.EINHEIT_MIN, C.EINHEIT_MIN, C.EINHEIT_MAX),
    "seed": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "a_faktor": SettingSpec("a", str, C.DEFAULT_A_FAKTOR, choices=C.A_FAKTOREN),
    "slack_quelle": SettingSpec("sq", str, C.DEFAULT_SLACK_QUELLE, choices=C.SLACK_QUELLEN),
    "slack_anteil": SettingSpec("sa", str, C.DEFAULT_SLACK_ANTEIL, choices=C.SLACK_ANTEILE),
    "slack_seed": SettingSpec("ss", int, C.DEFAULT_SLACK_SEED, 0, C.SEED_MAX),
    "slack_a_faktor": SettingSpec("sf", str, C.DEFAULT_SLACK_A_FAKTOR, choices=C.SLACK_A_FAKTOREN),
    "such_problem": SettingSpec("su", str, C.SUCH_PROBLEME[0], choices=C.SUCH_PROBLEME),
    "noise_problem": SettingSpec("np", str, C.NOISE_PROBLEME[0], choices=C.NOISE_PROBLEME),
    "noise_modell": SettingSpec("nmod", str, "QUBO", choices=C.NOISE_MODELLE),
    "noise_sigma": SettingSpec("nsig", str, C.NOISE_SIGMAS[1], choices=C.NOISE_SIGMAS),
}
SEED_KEYS = ("seed", "slack_seed")


def sichtbar(problem: str, slack_quelle: str) -> set[str]:
    """Die Schlüssel der Regler, die bei dieser Wahl gezeichnet werden."""
    keys = {"problem", "a_faktor", "slack_quelle", "slack_a_faktor", "such_problem", "noise_problem", "noise_modell", "noise_sigma"}
    kind = C.PROBLEM_KIND.get(problem)
    if kind == "mis":
        keys |= {"n_mis", "grad", "seed"}
    elif kind == "bis":
        keys |= {"n_bis", "grad", "seed"}
    elif kind == "knap":
        keys |= {"n_knap", "einheit", "seed"}
    if slack_quelle == C.SLACK_QUELLEN[1]:
        keys |= {"slack_anteil", "slack_seed"}
    return keys


def aktuell_sichtbar() -> set[str]:
    g = st.session_state.get
    return sichtbar(g("problem", C.DEFAULT_PROBLEM), g("slack_quelle", C.DEFAULT_SLACK_QUELLE))


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(state_key: str, roh):
    """Wert aus der Adresszeile auf einen gültigen Reglerwert bringen; None, wenn er nicht passt."""
    spec = SETTING_SPECS[state_key]
    try:
        value = spec.caster(roh)
    except (ValueError, TypeError):
        return None
    if spec.choices is not None:
        return value if value in spec.choices else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if state_key == "n_bis":
        value -= value % 2  # Bisektion braucht gerades n; der Regler hat Schrittweite 2 ab einem geraden Minimum
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = begrenzen(state_key, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration (nur gezeichnete Regler)."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Alle Regler setzen, die in der Konfiguration der Voreinstellung gezeichnet werden (fehlende Einträge: Standardwert)."""
    preset = C.PRESETS[name]
    vis = sichtbar(preset.get("problem", C.DEFAULT_PROBLEM), preset.get("slack_quelle", C.DEFAULT_SLACK_QUELLE))
    for state_key in vis:
        st.session_state[state_key] = preset.get(state_key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name der Voreinstellung, deren Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder gezeichnete Regler (ein Preset ohne Eintrag meint den Standardwert) mit dem Session State. Das Preset muss dasselbe Problem
    und dieselbe Schlupf-Quelle haben, sonst werden andere Regler gezeichnet. tests/test_layout.py prüft, dass jede Änderung eines Reglers die Markierung aufhebt."""
    vis = aktuell_sichtbar()
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(k, SETTING_SPECS[k].default) == preset.get(k, SETTING_SPECS[k].default) for k in vis):
            if sichtbar(preset.get("problem", C.DEFAULT_PROBLEM), preset.get("slack_quelle", C.DEFAULT_SLACK_QUELLE)) == vis:
                return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
