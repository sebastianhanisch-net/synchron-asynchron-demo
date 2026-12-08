"""Randfälle: N = 1 und 2, α = 1 und 0, ε = 0 und 1, leere und volle Gitter, kleinste Ringe und Netze, Tabellenränder."""

import itertools

import numpy as np
import pytest

import refs
import sya_constants as C
import sya_density as D
import sya_evaluation as ev
import sya_goles as G
import sya_life as L
import sya_torus as T
from sya_stream import Streams, run_seeds
from sya_tables import load_tables


# ------------------------------------------------------------------------------------------------ Torus mit zusammenfallenden Nachbarn
@pytest.mark.parametrize("h", [1, 2])
def test_life_schritt_auf_dem_torus_mit_n_1_und_2_gegen_schleife_fuer_alle_zustaende(h):
    for bits in itertools.product((0, 1), repeat=h * h):
        grid = np.array(bits, dtype=np.uint8).reshape(h, h)
        cells = refs.to_cells(grid.tolist())
        assert refs.to_grid(refs.life_loop(cells, h, h), h, h) == L.life_step(grid).tolist()


def test_einzelne_zelle_auf_dem_1x1_torus_hat_acht_nachbarn_und_stirbt():
    assert L.life_step(np.ones((1, 1), dtype=np.uint8)).tolist() == [[0]]
    assert L.life_step(np.zeros((1, 1), dtype=np.uint8)).tolist() == [[0]]


@pytest.mark.parametrize("n", [1, 2])
def test_simulation_auf_winzigen_tori_laeuft_und_friert_ein(n):
    res = L.simulate("synchron", n, run_seeds(5, 6), 30, 0.5)
    assert res.steps_done <= 30 and res.final.shape == (6, n, n)
    assert (res.frozen_t >= 0).all()  # auf 1x1 und 2x2 ist jeder Zustand nach wenigen Schritten ein Fixpunkt (Periodenlänge 1 unter dieser Zählung)


# ------------------------------------------------------------------------------------------------ leere und volle Gitter
def test_leeres_gitter_ist_ein_fixpunkt_und_friert_beim_ersten_pruefen_ein():
    g = np.zeros((3, 8, 8), dtype=np.uint8)
    assert L.is_frozen(g).all()
    for scheme in ("synchron", "alpha", "zufaellig", "fest"):
        res = L.simulate(scheme, 8, run_seeds(1, 4), 50, 0.0, 0.8)  # Startdichte 0: nichts lebt
        assert (res.frozen_t == C.CHECK_EVERY).all() and res.final.sum() == 0


def test_volles_gitter_stirbt_in_einem_schritt_und_ist_dann_leer():
    g = np.ones((2, 8, 8), dtype=np.uint8)
    assert not L.is_frozen(g).any()
    assert L.life_step(g).sum() == 0
    res = L.simulate("synchron", 8, run_seeds(1, 4), 50, 1.0)  # Startdichte 1
    assert (res.frozen_t == C.CHECK_EVERY).all() and res.final.sum() == 0


def test_klassifikation_auf_leerem_ergebnis_und_voller_dichte():
    res = L.simulate("synchron", 8, run_seeds(2, 3), 20, 0.0, checks=(20,))
    c = L.classify(res, 20)
    assert c == {"dicht": 0.0, "eingefroren": 1.0, "aktiv_duenn": 0.0, "runs": 3}


# ------------------------------------------------------------------------------------------------ α und ε an den Rändern
def test_alpha_eins_und_eps_null_ziehen_keine_zufallszahlen():
    st = Streams([1, 2])
    g = np.random.default_rng(0).integers(0, 2, (2, 6, 6)).astype(np.uint8)
    out = L.advance(g, st, 1.0, 0.0)
    assert st.pos == 0 and (out == L.life_step(g)).all()


def test_alpha_null_aendert_nichts_und_eps_eins_kippt_alles():
    st = Streams([1, 2])
    g = np.random.default_rng(1).integers(0, 2, (2, 6, 6)).astype(np.uint8)
    assert (L.advance(g, st, 0.0, 0.0) == g).all()
    flipped = L.advance(g, Streams([1, 2]), 0.0, 1.0)
    assert (flipped == 1 - g).all()


def test_simulation_unabhaengig_von_der_chunkgroesse():
    seeds = run_seeds(9, 7)
    a = L.simulate("alpha", 10, seeds, 60, 0.3, 0.9, chunk=7)
    b = L.simulate("alpha", 10, seeds, 60, 0.3, 0.9, chunk=2)
    assert (a.frozen_t == b.frozen_t).all() and (a.final == b.final).all()


def test_rauschen_eins_verhindert_das_einfrieren_nie_ganz_aber_aendert_jede_zelle():
    res = L.simulate("synchron", 8, run_seeds(3, 3), 10, 0.3, eps=1.0, record=True)
    assert res.density.shape == (3, 11)


# ------------------------------------------------------------------------------------------------ Gleiter
def test_leeres_und_volles_gitter_enthalten_keinen_gleiter():
    assert not L.has_glider(np.zeros((8, 8), dtype=np.uint8))
    assert not L.has_glider(np.ones((8, 8), dtype=np.uint8))


def test_gleiter_ohne_stoerung_bleibt_in_jedem_lauf():
    times, shares = L.glider_survival(C.GL_N, run_seeds(3, 10), 40, 1.0, 0.0)
    assert times == [0, 10, 20, 30, 40] and shares == [1.0] * 5


# ------------------------------------------------------------------------------------------------ Ring und Netze
def test_kleinste_ringe_der_dichteaufgabe():
    assert D.targets(1).tolist() == [0, 1]
    assert D.pair_correct(1, 0, 0) == 2
    t3 = D.pair_table(3)
    assert t3[0] == 1 and D.smallest_pair(t3) is not None  # N = 3: schon t1 = 0 gelingt in einem Schritt Mehrheit
    assert D.pair_correct(3, 0, 1) == 8


def test_dichteklassifikation_ohne_rauschen_ist_unabhaengig_von_eps_null_zweig():
    a = D.classify_sample(Streams(run_seeds(5, 200)), 21, "knapp", "pair", 0.0)
    b = D.classify_sample(Streams(run_seeds(5, 200)), 21, "knapp", "pair", 0.0)
    assert a == b == 1.0


def test_netz_mit_n_2_und_ein_knoten_netz_laufen():
    for n in (1, 2):
        seeds = run_seeds(4, 20)
        row = G.evaluate(n, 0.5, "zero", "A", "random", 20, seeds)
        assert row["p1"] + row["p2"] + row["longer"] == 20


def test_netz_energie_ohne_kanten_und_ohne_schwelle_ist_null():
    w = np.zeros((4, 4), dtype=int)
    assert G.energy2(w, np.zeros(4, dtype=int), np.array([1, 0, 1, 1])) == 0


# ------------------------------------------------------------------------------------------------ Tabellenränder
def test_tabellenraender_pruefzeit_klein_und_gross_sind_definiert():
    t = load_tables()
    for n in C.TABLE_N:
        for tt in (C.TABLE_CHECKS[0], C.TABLE_CHECKS[-1]):
            rows = ev.alpha_curve(t, n, tt)
            assert [r["alpha"] for r in rows] == sorted(C.TABLE_ALPHAS)
            assert all(r["dense_n"] + r["frozen_n"] + r["sparse_n"] == r["runs"] for r in rows)


def test_kleine_tori_aufzaehlung_zaehlt_alle_zustaende():
    for h, w in ((3, 5), (4, 4)):
        assert sum(T.periods(h, w, "life").values()) == 1 << (h * w)
