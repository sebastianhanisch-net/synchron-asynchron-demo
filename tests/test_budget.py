"""Rechenbudget: die Live-Rechnung ist als feste Zahl begrenzt (Läufe × Schritte × N²), nie an der Uhr; kein Test hängt an einer Laufzeit.

Die Grenzen stehen in sya_constants; Cloud-Zeiten sind nicht gemessen (Annahme: 3- bis 5-mal langsamer als lokal)."""

import pytest

import sya_constants as C
import sya_evaluation as ev
import sya_presets as P


@pytest.mark.parametrize("scheme", ["synchron", "alpha"])
def test_budget_cell_steps_is_never_exceeded(scheme):
    for runs in (10, 100):
        for n in (24, 48, 128):
            for steps in (100, 3000, 16000):
                used, cut = ev.budget_steps(scheme, runs, n, steps)
                assert 1 <= used <= steps and cut == (used < steps)
                assert used == 1 or runs * used * n * n <= C.BUDGET_CELL_STEPS


def test_budget_sequential_is_never_exceeded():
    for n in (24, 32, 48):
        used, cut = ev.budget_steps("zufaellig", C.LIVE_RUNS, n, 1000)
        assert used == 1 or C.LIVE_RUNS * used * n * n <= C.BUDGET_SEQ_UPDATES
        assert cut == (used < 1000)


def test_budget_default_view_is_not_cut():
    used, cut = ev.budget_steps("synchron", C.LIVE_RUNS, C.DEFAULTS["e1_n"], C.DEFAULTS["e1_steps"])
    assert (used, cut) == (1000, False)


def test_every_experiment_1_setting_fits_the_cell_step_budget_or_is_cut_visibly():
    for n in C.E1_N_OPTIONS:
        for steps in C.E1_STEPS_OPTIONS:
            for scheme in ("synchron", "alpha"):
                used, cut = ev.budget_steps(scheme, C.LIVE_RUNS, n, steps)
                assert C.LIVE_RUNS * used * n * n <= C.BUDGET_CELL_STEPS
                assert cut == (used < steps)
    # nur die größte Wahl ist nicht gekürzt (10 Läufe, N = 48, 3 000 Schritte: 6,9·10⁷ Zell-Schritte)
    assert ev.budget_steps("alpha", C.LIVE_RUNS, 48, 3000) == (3000, False)


def test_sequential_experiment_1_settings_in_the_presets_are_cut_as_the_help_says():
    preset = C.PRESETS["Life zufällig sequentiell"]
    used, cut = ev.budget_steps("zufaellig", C.LIVE_RUNS, C.DEFAULTS["e1_n"], preset["e1_steps"])
    assert (used, cut) == (100, False)  # N = 32, 10 Läufe, 100 Durchläufe: 1,0·10⁶ Einzelaktualisierungen
    used, cut = ev.budget_steps("zufaellig", C.LIVE_RUNS, 48, 1000)
    assert cut and used == C.BUDGET_SEQ_UPDATES // (C.LIVE_RUNS * 48 * 48)


def test_experiment_2_live_point_budget_by_size():
    """Prüfzeit 16 000: Live-Punkt N = 24 voll, N = 32 und 48 gekürzt (Zahlen nur als Budget, nicht als Uhr)."""
    assert ev.budget_steps("alpha", C.LIVE_RUNS, 24, 16000)[1] is False
    assert ev.budget_steps("alpha", C.LIVE_RUNS, 32, 16000) == (9765, True)
    assert ev.budget_steps("alpha", C.LIVE_RUNS, 48, 16000) == (4340, True)


def test_the_largest_live_sizes_of_the_other_experiments_are_bounded_constants():
    assert C.G_N_MAX <= 30 and C.G_NETS == 200
    assert C.GL_RUNS * C.GL_N ** 2 * C.GL_STEPS_MAX <= C.BUDGET_CELL_STEPS
    assert C.D_STARTS * max(C.D_NS_OPTIONS) * 2 * max(C.D_NS_OPTIONS) <= 2 * C.BUDGET_CELL_STEPS  # 1 000 Starts, N = 301, 2N Schritte (GKL), einfache Ringschritte
    assert max(C.D_N_OPTIONS) <= 19 and C.D_RULES_LIVE == 11


def test_frozen_table_matches_the_constants():
    from sya_tables import load_tables

    a = load_tables()["alpha"]
    for n in C.TABLE_N:
        assert a[str(n)]["runs"] == C.TABLE_RUNS[n] and a[str(n)]["steps"] == C.TABLE_STEPS and a[str(n)]["checks"] == list(C.TABLE_CHECKS)
        assert sorted(float(k) for k in a[str(n)]["cells"]) == list(C.TABLE_ALPHAS)


def test_live_sliders_stay_inside_the_budget_ranges():
    assert P.SETTING_SPECS["e2_live_n"].options == C.E2_LIVE_N_OPTIONS
    assert max(C.E2_LIVE_N_OPTIONS) == 48
