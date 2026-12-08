"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink mit Begrenzen und Einrasten."""

import pytest

import sya_constants as C
import sya_presets as P


def _passt(spec: P.SettingSpec, value) -> bool:
    if spec.options is not None:
        return value in spec.options
    return spec.lo <= value <= spec.hi


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name  # was ein Preset nicht nennt, bekommt apply_preset aus dem Standard
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_control_bounds():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            assert _passt(P.SETTING_SPECS[key], value), (name, key, value)


def test_defaults_are_inside_the_control_bounds():
    for key, spec in P.SETTING_SPECS.items():
        assert _passt(spec, spec.default), key


def test_default_preset_is_empty_and_equals_the_defaults():
    first = next(iter(C.PRESETS))
    assert C.PRESETS[first] == {}
    assert set(P.SETTING_SPECS) == set(C.DEFAULTS)
    assert all(P.SETTING_SPECS[k].default == C.DEFAULTS[k] for k in C.DEFAULTS)


def test_setting_specs_have_unique_url_params():
    params = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(params) == len(set(params))


def test_every_preset_differs_from_the_default_except_the_first_and_the_no_effect_case():
    """Jedes Preset zeigt, was sein Name sagt: es weicht vom Standard ab; Ausnahme: das Standard-Preset selbst."""
    names = list(C.PRESETS)
    for name in names[1:]:
        diff = {k: v for k, v in C.PRESETS[name].items() if v != C.DEFAULTS[k]}
        assert diff, name


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_texts_name_their_values(name):
    """Der Name nennt die Werte, die das Preset setzt (Zahlen im Namen stehen im Preset)."""
    p = C.PRESETS[name]
    if "α = 0,80" in name:
        assert p["e1_alpha"] == 0.80 and p["e1_scheme"] == "α-asynchron"
    if "α = 0,94" in name:
        assert p["e1_alpha"] == 0.94 and p["e1_scheme"] == "α-asynchron"
    if "durchweg −1" in name:
        assert p["g_diag"] == "durchweg −1"
    if "α = 1, ε = 0" in name:
        assert p["gl_alpha"] == 1.0 and p["gl_eps"] == 0.0
    if "10⁻²" in name:
        assert p["d_eps"] == 1e-2
    if "zufällig sequentiell" in name:
        assert p["e1_scheme"] == "zufällig sequentiell"


def test_snap_to_options_and_bounds():
    spec = P.SETTING_SPECS["e1_n"]
    assert P._snap(spec, 33) == 32 and P._snap(spec, 1000) == 48 and P._snap(spec, 24) == 24
    spec = P.SETTING_SPECS["e1_alpha"]
    assert P._snap(spec, 5.0) == 1.0 and P._snap(spec, -1.0) == 0.70
    spec = P.SETTING_SPECS["e1_scheme"]
    assert P._snap(spec, "unbekannt") is None and P._snap(spec, "synchron") == "synchron"
    spec = P.SETTING_SPECS["d_eps"]
    assert P._snap(spec, 0.004) == 3e-3


def test_the_no_effect_preset_is_a_no_effect_case_in_the_data():
    """Preset „Gleiter ohne Störung“: α = 1 und ε = 0 verlangt, dass der Gleiter in jedem Lauf bleibt (Zahl aus der Rechnung, nicht aus dem Namen)."""
    import sya_life as L
    from sya_stream import run_seeds

    times, shares = L.glider_survival(C.GL_N, run_seeds(7, 20), 40, 1.0, 0.0)
    assert shares[-1] == 1.0 and times[-1] == 40
