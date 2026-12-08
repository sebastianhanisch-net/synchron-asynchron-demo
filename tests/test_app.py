"""End-to-end über Streamlits AppTest: Standardansicht, jedes Preset, jeder Regler an beiden Rändern, Live-Punkt, Zufalls-Seed.
Geprüft wird, dass kein Python-Fehler auftritt (insbesondere keine doppelten Element-IDs und keine Reglergrenzen mit min == max) und dass die Verdikte zur Einstellung passen."""

import os
import re

import pytest
from streamlit.testing.v1 import AppTest

import sya_constants as C
import sya_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio")


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def _texte(at) -> list[str]:
    return [e.value for kind in (at.info, at.success, at.warning) for e in kind]


def _preset(at, name):
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception_and_shows_every_section():
    at = _fresh_app()
    titel = [s.value for s in at.subheader]
    for teil in ("Experiment 1", "Experiment 2", "Experiment 3", "Experiment 4", "Experiment 5", "Wo die Annahmen enden"):
        assert any(teil in t for t in titel), teil
    assert any("Kernfrage" in m.value for m in at.markdown)
    assert any(e.label == "📐 Mathematische Formulierung" for e in at.expander)
    assert any(e.label.startswith("So funktioniert") for e in at.expander)
    assert not at.error


def test_default_view_states_its_conditions_in_every_verdict():
    at = _fresh_app()
    texte = _texte(at)
    assert any("Torus 32 × 32" in t and "Startdichte 0,30" in t and "10 Läufe" in t for t in texte)  # Experiment 1
    assert any("Mitte bei" in t and "N = 64" in t for t in texte)  # Experiment 2
    assert any("Netzen: parallel Fixpunkt" in t for t in texte)  # Experiment 3
    assert any("Gleiter" in t and "Torus 32 × 32" in t for t in texte)  # Experiment 4
    assert any("Zuständen richtig klassifiziert" in t for t in texte)  # Experiment 5 exakt
    assert any("elementaren Regeln" in t for t in texte)
    assert any("Starts" in t and "GKL" in t for t in texte)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_runs_without_exception(name):
    at = _preset(_fresh_app(), name)
    assert _texte(at)


def test_preset_freezing_shows_frozen_runs_in_its_verdict():
    at = _preset(_fresh_app(), "Einfrieren bei α = 0,94")
    verdict = next(t for t in _texte(at) if t.startswith("Bei α = 0,94"))
    k = int(re.search(r"Schritten (\d+) von 10 Läufen eingefroren", verdict).group(1))
    assert k > 0 and "3 000 Schritten" in verdict


def test_preset_without_effect_shows_the_no_effect_sentence():
    at = _preset(_fresh_app(), "Gleiter ohne Störung (α = 1, ε = 0)")
    assert any("Kein Effekt" in t and "100 von 100" in t for t in _texte(at))


def test_preset_counter_case_shows_a_counter_case():
    at = _preset(_fresh_app(), "Goles: Gegenfall durchweg −1")
    assert any("Gegenfall" in t and "Zusage des Satzes gilt hier nicht" in t for t in _texte(at))


def test_preset_noise_names_its_noise():
    at = _preset(_fresh_app(), "Dichteaufgabe: Rauschen ε = 10⁻²")
    assert any("ε = 0,01" in t and "GKL" in t for t in _texte(at))


def test_preset_sequential_names_its_clock():
    at = _preset(_fresh_app(), "Life zufällig sequentiell")
    assert any(t.startswith("Zufällig sequentiell:") and "Durchläufen" in t for t in _texte(at))


def _randwerte(spec):
    if spec.options is not None:
        return spec.options[0], spec.options[-1]
    return spec.lo, spec.hi


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_every_control_at_both_edges_does_not_raise(key):
    spec = P.SETTING_SPECS[key]
    for wert in _randwerte(spec):
        at = _fresh_app()
        if key == "e1_alpha":  # gesperrt, solange der Takt nicht α-asynchron ist
            _regler(at, "e1_scheme").set_value("α-asynchron").run(timeout=TIMEOUT)
        _regler(at, key).set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (key, wert, [str(e) for e in at.exception])
        assert not at.error


def test_largest_experiment_1_setting_runs_inside_the_budget():
    at = _fresh_app()
    for key, wert in (("e1_scheme", "α-asynchron"), ("e1_n", 48), ("e1_steps", 3000)):
        _regler(at, key).set_value(wert)
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert any("3 000 Schritten" in t and "Torus 48 × 48" in t and "gekürzt" not in t for t in _texte(at))


def test_budget_cut_is_announced_in_the_verdict():
    at = _fresh_app()
    for key, wert in (("e1_scheme", "zufällig sequentiell"), ("e1_n", 48), ("e1_steps", 1000)):
        _regler(at, key).set_value(wert)
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Rechenbudget hat die Durchläufe von 1 000 auf 65 gekürzt" in t for t in [w.value for w in at.warning])


def test_alpha_control_exists_only_for_the_alpha_asynchronous_clock():
    at = _fresh_app()
    with pytest.raises(AssertionError):
        _regler(at, "e1_alpha")  # beim Takt synchron wäre er ohne Wirkung
    _regler(at, "e1_scheme").set_value("α-asynchron").run(timeout=TIMEOUT)
    assert _regler(at, "e1_alpha").value == C.DEFAULTS["e1_alpha"]
    _regler(at, "e1_scheme").set_value("zufällig sequentiell").run(timeout=TIMEOUT)
    with pytest.raises(AssertionError):
        _regler(at, "e1_alpha")


def test_live_point_button_shows_its_result_and_hides_it_after_a_change():
    at = _fresh_app()
    _regler(at, "e2_live_n").set_value(24)
    _regler(at, "e2_live_alpha").set_value(0.94)
    at.run(timeout=TIMEOUT)
    at.button(key="e2_live_button").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any(t.startswith("Live-Punkt: α = 0,94, Torus 24 × 24, 10 Läufe") for t in _texte(at))
    _regler(at, "e2_t").set_value(4000).run(timeout=TIMEOUT)
    assert not any(t.startswith("Live-Punkt:") for t in _texte(at))


def test_seed_button_changes_the_seed_inside_its_bounds():
    at = _fresh_app()
    at.sidebar.button[-1].click().run(timeout=TIMEOUT)
    assert not at.exception
    seed = _regler(at, "seed").value
    assert 0 <= seed <= C.SEED_MAX


def test_same_seed_gives_the_same_view_and_another_seed_a_different_one():
    a = _fresh_app()
    b = _fresh_app()
    assert _texte(a) == _texte(b)
    _regler(b, "seed").set_value(7).run(timeout=TIMEOUT)
    assert not b.exception
    assert _texte(a) != _texte(b)
