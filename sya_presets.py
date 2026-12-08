"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste steht in SETTING_SPECS; ein Preset setzt JEDEN Regler (was es nicht nennt, bekommt den Standardwert), damit die
Hervorhebung des aktiven Presets zum angezeigten Fall passt."""

import random
from dataclasses import dataclass

import streamlit as st

import sya_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


D = C.DEFAULTS
SETTING_SPECS = {
    "e1_scheme": SettingSpec("sch", str, D["e1_scheme"], options=C.SCHEME_OPTIONS),
    "e1_alpha": SettingSpec("a", float, D["e1_alpha"], C.E1_ALPHA_MIN, C.E1_ALPHA_MAX),
    "e1_p": SettingSpec("p", float, D["e1_p"], C.E1_P_MIN, C.E1_P_MAX),
    "e1_n": SettingSpec("n", int, D["e1_n"], options=C.E1_N_OPTIONS),
    "e1_steps": SettingSpec("t", int, D["e1_steps"], options=C.E1_STEPS_OPTIONS),
    "e2_n": SettingSpec("tn", int, D["e2_n"], options=C.TABLE_N),
    "e2_t": SettingSpec("tt", int, D["e2_t"], options=C.TABLE_CHECKS),
    "e2_live_alpha": SettingSpec("la", float, D["e2_live_alpha"], C.E2_LIVE_ALPHA_MIN, C.E2_LIVE_ALPHA_MAX),
    "e2_live_n": SettingSpec("ln", int, D["e2_live_n"], options=C.E2_LIVE_N_OPTIONS),
    "g_n": SettingSpec("gn", int, D["g_n"], C.G_N_MIN, C.G_N_MAX),
    "g_dens": SettingSpec("gd", float, D["g_dens"], C.G_DENS_MIN, C.G_DENS_MAX),
    "g_diag": SettingSpec("gg", str, D["g_diag"], options=C.DIAG_OPTIONS),
    "g_rule": SettingSpec("gr", str, D["g_rule"], options=C.RULE_OPTIONS),
    "g_order": SettingSpec("go", str, D["g_order"], options=C.ORDER_OPTIONS),
    "gl_alpha": SettingSpec("ga", float, D["gl_alpha"], options=C.GL_ALPHA_OPTIONS),
    "gl_eps": SettingSpec("ge", float, D["gl_eps"], options=C.GL_EPS_OPTIONS),
    "gl_steps": SettingSpec("gs", int, D["gl_steps"], C.GL_STEPS_MIN, C.GL_STEPS_MAX),
    "d_n": SettingSpec("dn", int, D["d_n"], options=C.D_N_OPTIONS),
    "d_t1": SettingSpec("d1", int, D["d_t1"], 0, C.D_T1_MAX),
    "d_t2": SettingSpec("d2", int, D["d_t2"], 0, C.D_T2_MAX),
    "d_ns": SettingSpec("ds", int, D["d_ns"], options=C.D_NS_OPTIONS),
    "d_eps": SettingSpec("de", float, D["d_eps"], options=C.D_EPS_OPTIONS),
    "d_start": SettingSpec("dk", str, D["d_start"], options=C.D_START_OPTIONS),
    "seed": SettingSpec("seed", int, D["seed"], 0, C.SEED_MAX),
}
PRESET_KEYS = tuple(SETTING_SPECS)


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key):
    return SETTING_SPECS[state_key].options


def _snap(spec: SettingSpec, value):
    """Wert auf den Regler bringen: Auswahl auf eine erlaubte Option (Zahlen auf die nächste), Bereich auf die Grenzen; None, wenn nichts passt."""
    if spec.options is not None:
        if value in spec.options:
            return value
        if spec.caster in (int, float):
            return min(spec.options, key=lambda o: abs(o - value))
        return None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt bzw. auf die nächste erlaubte Option."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = _snap(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError):
                continue
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler: den Wert des Presets oder, wenn es ihn nicht nennt, den Standardwert."""
    for state_key, spec in SETTING_SPECS.items():
        st.session_state[state_key] = C.PRESETS[name].get(state_key, spec.default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos: jeder Regler aus SETTING_SPECS wird verglichen)."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, spec.default) == preset.get(state_key, spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt alle Regler):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
