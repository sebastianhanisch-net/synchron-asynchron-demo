"""Verdikte als reine Funktionen `(Art, Text)`: jeder Zweig, jede Reglerstellung am Rand; die Texte nennen ihre Bedingungen und sind in jedem Zweig wahr."""

import pytest

import sya_constants as C
import sya_evaluation as ev
from sya_tables import load_tables

T = load_tables()
ARTEN = {"success", "info", "warning"}


def _ok(v):
    kind, text = v
    assert kind in ARTEN and isinstance(text, str) and text
    return kind, text


# ------------------------------------------------------------------------------------------------ Formatierung
def test_zahlenformat():
    assert ev.de(0.5) == "0,50" and ev.de(0.8764, 3) == "0,876"
    assert ev.gde(0.0001) == "0,0001" and ev.gde(1e-5) == "1e-05"
    assert ev.pct(0.123, 1) == "12,3 %" and ev.pct(1.0) == "100 %"
    assert ev.thousands(16000) == "16 000"
    assert ev.binom_se(0.5, 100) == pytest.approx(0.05) and ev.binom_se(0.0, 10) == 0.0


# ------------------------------------------------------------------------------------------------ Experiment 1
def test_verdict_clock_branches():
    k, t = _ok(ev.verdict_clock("synchron", 1.0, 32, 0.3, 10, 4, 1000, 1000))
    assert k == "info" and "4 von 10" in t and "Torus 32 × 32" in t and "Startdichte 0,30" in t and "gekürzt" not in t
    k, t = _ok(ev.verdict_clock("alpha", 0.94, 32, 0.3, 10, 7, 3000, 3000))
    assert "α = 0,94" in t and "7 von 10" in t and "3 000 Schritten" in t
    k, t = _ok(ev.verdict_clock("alpha", 1.0, 32, 0.3, 10, 0, 100, 100))
    assert t.startswith("Synchron (α = 1)")  # α = 1 ist synchron und wird so genannt
    k, t = _ok(ev.verdict_clock("zufaellig", 0.8, 32, 0.3, 10, 10, 100, 100))
    assert "Durchläufen" in t and "10 von 10" in t and "1 024" in t
    k, t = _ok(ev.verdict_clock("alpha", 0.9, 48, 0.3, 10, 0, 100, 5000))
    assert k == "warning" and "gekürzt" in t and "5 000" in t and "100" in t


# ------------------------------------------------------------------------------------------------ Experiment 2
def test_cell_shares_add_up_to_one():
    cell = T["alpha"]["64"]["cells"]["0.88"]
    s = ev.cell_shares(cell, 64, 16000)
    assert s["dense_n"] + s["frozen_n"] + s["sparse_n"] == s["runs"] == 200
    assert s["dicht"] + s["eingefroren"] + s["aktiv_duenn"] == pytest.approx(1.0)


def test_middle_branches():
    assert ev.middle([(0.8, 1.0), (0.9, 0.0)]) == pytest.approx(0.85)
    assert ev.middle([(0.8, 1.0), (0.9, 0.9)]) is None  # fällt nie unter ½
    assert ev.middle([(0.8, 0.2), (0.9, 0.1)]) is None  # liegt schon darunter
    assert ev.middle([(0.8, 0.5), (0.9, 0.0)]) == pytest.approx(0.8)


def test_transition_span_branches():
    curve = [{"alpha": 0.8, "dicht": 1.0, "eingefroren": 0.0}, {"alpha": 0.9, "dicht": 0.5, "eingefroren": 0.1}, {"alpha": 1.0, "dicht": 0.0, "eingefroren": 1.0}]
    assert ev.transition_span(curve) == (0.8, 1.0)
    assert ev.transition_span([{"alpha": 0.8, "dicht": 0.5, "eingefroren": 0.0}]) == (None, None)


@pytest.mark.parametrize("n", C.TABLE_N)
@pytest.mark.parametrize("t", C.TABLE_CHECKS)
def test_verdict_transition_is_defined_for_every_table_cell(n, t):
    k, text = _ok(ev.verdict_transition(T, n, t))
    assert k == "info" and f"N = {n}" in text and ev.thousands(t) in text


def test_verdict_transition_names_the_non_stationary_points():
    for n in C.TABLE_N:
        bad = [s for s in ev.stationarity(T, n) if not s["stationary"]]
        _, text = ev.verdict_transition(T, n, 16000)
        for s in bad:
            assert f"bei α = {ev.de(s['alpha'])} noch nicht stationär" in text
        if not bad:
            assert "Kein Rasterpunkt verletzt" in text


# ------------------------------------------------------------------------------------------------ Experiment 3
def _row(**kw):
    base = {"nets": 200, "n": 10, "dens": 0.5, "rule": "A", "order": "random", "p1": 150, "p2": 50, "longer": 0, "fixed": 200, "increased": 0, "max_sweeps": 100}
    base.update(kw)
    return base


def test_verdict_goles_branches():
    k, t = _ok(ev.verdict_goles(_row(), "nonneg"))
    assert k == "success" and "stimmt mit dem Satz überein" in t and "150 von 200" in t and "Regel A" in t
    k, t = _ok(ev.verdict_goles(_row(longer=3), "zero"))
    assert k == "warning" and "widerspricht" in t
    k, t = _ok(ev.verdict_goles(_row(fixed=190), "nonneg"))
    assert k == "warning"
    k, t = _ok(ev.verdict_goles(_row(increased=2), "zero"))
    assert k == "warning"
    k, t = _ok(ev.verdict_goles(_row(fixed=120, increased=30), "neg"))
    assert k == "info" and "Gegenfall" in t and "80 Netze" in t
    k, t = _ok(ev.verdict_goles(_row(rule="B"), "allneg"))
    assert k == "info" and "kein Gegenfall" in t.replace("keinen Gegenfall", "kein Gegenfall")
    k, t = _ok(ev.verdict_goles(_row(order="fixed"), "zero"))
    assert "feste Reihenfolge" in t


def test_verdict_goles_never_calls_a_negative_diagonal_a_violation():
    """Bei negativer Diagonale ist ein Gegenfall keine Verletzung des Satzes: die Art ist nie „warning“, solange parallel nichts über Periode 2 liegt."""
    for fixed in (0, 100, 200):
        for inc in (0, 50):
            for diag in ("neg", "allneg"):
                assert ev.verdict_goles(_row(fixed=fixed, increased=inc), diag)[0] == "info"


# ------------------------------------------------------------------------------------------------ Experiment 4
def test_verdict_glider_branches():
    k, t = _ok(ev.verdict_glider(1.0, 0.0, 100, 100, 100, 32))
    assert "100 von 100" in t and "Kein Effekt" in t and "100,0 %" in t
    k, t = _ok(ev.verdict_glider(0.99, 0.0, 100, 4, 100, 32))
    assert "4 von 100" in t and "Kein Effekt" not in t and "α^(4t)" in t and "1,8 %" in t
    k, t = _ok(ev.verdict_glider(0.999, 1e-4, 50, 60, 100, 32))
    assert "ε = 0,0001" in t and "Torus 32 × 32" in t


def test_glider_approximation_values():
    assert ev.glider_approx(1.0, 100) == 1.0
    assert ev.glider_approx(0.99, 100) == pytest.approx(0.99 ** 400)
    assert ev.glider_approx(0.9, 0) == 1.0


# ------------------------------------------------------------------------------------------------ Experiment 5
def test_verdict_pair_branches():
    k, t = _ok(ev.verdict_pair(7, 2, 3, 128, (2, 3)))
    assert k == "success" and "128 von 128" in t and "(2, 3)" in t
    k, t = _ok(ev.verdict_pair(7, 0, 0, 35, (2, 3)))
    assert k == "info" and "35 von 128" in t
    k, t = _ok(ev.verdict_pair(7, 0, 0, 35, None))
    assert "kein Paar" in t


def test_verdict_single_rules_branches():
    k, t = _ok(ev.verdict_single_rules(17, None))
    assert "nicht gemessen" in t
    rec = T["density"]["single"]["7"]
    k, t = _ok(ev.verdict_single_rules(7, rec))
    assert "streng 0 die Aufgabe" in t and "großzügig 4" in t and "122" in t
    rec9 = T["density"]["single"]["9"]
    _, t9 = ev.verdict_single_rules(9, rec9)
    assert "großzügig 0 (keine;" in t9


def test_verdict_sample_branches():
    k, t = _ok(ev.verdict_sample(51, 1000, "bernoulli", 0.0, 1000, 850))
    assert "Wahrscheinlichkeit ½" in t and "100,0 %" in t and "85,0 %" in t and "(25, 26)" in t and "ε = 0" in t
    k, t = _ok(ev.verdict_sample(51, 1000, "knapp", 0.01, 40, 30))
    assert "genau (N + 1) / 2 oder (N − 1) / 2 Einsen" in t and "ε = 0,01" in t
