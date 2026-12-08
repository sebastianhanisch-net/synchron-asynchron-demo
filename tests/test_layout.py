"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Der Test unten stellt
sicher, dass wirklich JEDER Regler der Seitenleiste dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sya_constants as C
import sya_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _passt_zu_preset(key, wert) -> bool:
    """Entspräche der Zustand „Standard mit diesem einen geänderten Regler“ (e1_alpha mit Takt α-asynchron) genau einem Preset?"""
    zustand = dict(C.DEFAULTS)
    if key == "e1_alpha":
        zustand["e1_scheme"] = "α-asynchron"
    zustand[key] = wert
    return any(all(zustand[k] == preset.get(k, C.DEFAULTS[k]) for k in C.DEFAULTS) for preset in C.PRESETS.values())


def _anderer_wert(spec: P.SettingSpec, aktuell, key):
    """Ein erlaubter Wert, der vom aktuellen abweicht und nicht zufällig genau ein Preset ergibt: Randwerte bzw. Optionen."""
    kandidaten = list(spec.options) if spec.options is not None else [spec.hi, spec.lo]
    return next(w for w in kandidaten if w != aktuell and not _passt_zu_preset(key, w))


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))  # das Stylesheet setzt an der Klasse des Containers an
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"
    assert set(P.SETTING_SPECS) - schluessel == {"e1_alpha"}  # α erscheint nur beim Takt α-asynchron (sonst ohne Wirkung)
    at.sidebar.selectbox(key="e1_scheme").set_value("α-asynchron").run()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    assert set(P.SETTING_SPECS) <= schluessel


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    if state_key == "e1_alpha":  # gesperrt, solange der Takt nicht α-asynchron ist; der Takt α-asynchron allein ist schon das Preset „α = 0,80“, erst α = 1 weicht ab
        _regler(at, "e1_scheme").set_value("α-asynchron").run()
    regler = _regler(at, state_key)
    regler.set_value(_anderer_wert(spec, regler.value, state_key)).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "primary" not in _typen(at).values()
    # erneutes Anklicken markiert wieder
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_ein_preset_setzt_jeden_regler_auch_den_ohne_eintrag():
    """Erst ein Preset mit vielen Änderungen, dann ein Preset, das fast nichts nennt: alle übrigen Regler stehen wieder auf dem Standard."""
    at = _app()
    at.sidebar.button(key="preset_Einfrieren bei α = 0,94").click().run()
    assert _regler(at, "e1_steps").value == 3000
    at.sidebar.button(key="preset_Goles: Gegenfall durchweg −1").click().run()
    assert _regler(at, "e1_steps").value == C.DEFAULTS["e1_steps"]
    assert _regler(at, "e1_scheme").value == C.DEFAULTS["e1_scheme"]
    assert _regler(at, "g_diag").value == "durchweg −1"
