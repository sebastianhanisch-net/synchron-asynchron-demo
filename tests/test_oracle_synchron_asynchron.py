"""Orakel-Tests (DEMO-PLAYBOOK §12): Life, elementare Regeln, Goles-Netze und Dichteklassifikation gegen unabhängige Rechenwege.

Die Vergleichsfassungen stehen in tests/refs.py (reine Schleifen, Mengen, Tupel und Wörterbücher, aus der Definition). Die Handwerte sind die Handbeispiele des
Plans (Blinker, Gleiter, Pulsar, Pentadecathlon, Netze n = 3, Regel 184 und 232, Beispielzustand 1101001)."""

import itertools

import numpy as np
import pytest

import refs
import sya_density as D
import sya_goles as G
import sya_life as L
import sya_torus as T
from sya_stream import Streams, run_seeds


# ------------------------------------------------------------------------------------------------ Life
def _grid_np(cells, h, w):
    return np.array(refs.to_grid(cells, h, w), dtype=np.uint8)


def test_life_schritt_gleich_schleife_auf_zufallsgittern():
    rng = Streams(run_seeds(5, 1))
    for h, w in ((7, 9), (5, 5), (3, 3), (4, 6), (1, 1), (2, 2), (1, 5)):
        for _ in range(8):
            g = (rng.random(h * w)[0].reshape(h, w) < 0.4).astype(np.uint8)
            cells = refs.to_cells(g.tolist())
            assert L.life_step(g).tolist() == refs.to_grid(refs.life_loop(cells, h, w), h, w), (h, w)


def test_blinker_gleiter_pulsar_pentadecathlon_von_hand():
    blink = {(2, 1), (2, 2), (2, 3)}
    senkrecht = {(1, 2), (2, 2), (3, 2)}
    assert L.life_step(_grid_np(blink, 5, 5)).tolist() == refs.to_grid(senkrecht, 5, 5)
    assert refs.min_period(blink, 5, 5, 4) == 2
    assert len(blink ^ senkrecht) == 4  # vier Zellen ändern sich je Schritt
    block = {(1, 1), (1, 2), (2, 1), (2, 2)}
    assert L.life_step(_grid_np(block, 6, 6)).tolist() == refs.to_grid(block, 6, 6)
    gl = refs.pattern([".O.", "..O", "OOO"], 4, 4)
    cur = _grid_np(gl, 12, 12)
    wechsel = []
    for _ in range(4):
        nxt = L.life_step(cur)
        wechsel.append(int((nxt != cur).sum()))
        cur = nxt
    assert wechsel == [4, 4, 4, 4]
    assert cur.tolist() == refs.to_grid({((i + 1) % 12, (j + 1) % 12) for i, j in gl}, 12, 12)
    pulsar = refs.pattern(["..OOO...OOO..", ".............", "O....O.O....O", "O....O.O....O", "O....O.O....O", "..OOO...OOO..", ".............",
                           "..OOO...OOO..", "O....O.O....O", "O....O.O....O", "O....O.O....O", ".............", "..OOO...OOO.."], 4, 4)
    assert len(pulsar) == 48
    g = _grid_np(pulsar, 22, 22)
    z = g
    for k in range(1, 7):
        z = L.life_step(z)
        if (z == g).all():
            assert k == 3
            break
    else:
        pytest.fail("Pulsar kehrt nicht zurück")
    penta = refs.pattern(["..O....O..", "OO.OOOO.OO", "..O....O.."], 10, 10)
    g = _grid_np(penta, 30, 30)
    z = g
    for k in range(1, 21):
        z = L.life_step(z)
        if (z == g).all():
            assert k == 15
            break
    else:
        pytest.fail("Pentadecathlon kehrt nicht zurück")


def test_alpha_schritt_ist_neu_auf_der_menge_und_alt_ausserhalb():
    """Handbeispiel A: Ergebnis gleich synchron genau dann, wenn alle vier sich ändernden Zellen aktualisiert wurden."""
    blink = {(2, 1), (2, 2), (2, 3)}
    senkrecht = {(1, 2), (2, 2), (3, 2)}
    aend = blink ^ senkrecht
    cells = [(i, j) for i in range(5) for j in range(5)]
    g = _grid_np(blink, 5, 5)
    rng = Streams(run_seeds(2, 1))
    for _ in range(300):
        bits = rng.random(25)[0] < 0.5
        mask = bits.reshape(5, 5)
        u = {c for c in cells if mask[c]}
        res = refs.to_cells(L.apply_update_mask(g, mask).tolist())
        s = refs.life_loop(blink, 5, 5)
        erwartet = {c for c in cells if ((c in s) if c in u else (c in blink))}
        assert res == erwartet
        assert (res == senkrecht) == aend.issubset(u)


def test_alpha_schritt_blinker_trifft_mit_wahrscheinlichkeit_alpha_hoch_4():
    """Exakt: alpha^4 (unabhängige Zellen). Gemessen über 30 000 Läufe (Zufalls-Seed fest), Band ± 5 Standardfehler."""
    runs = 30000
    blink = {(2, 1), (2, 2), (2, 3)}
    senkrecht = _grid_np({(1, 2), (2, 2), (3, 2)}, 5, 5)
    g = np.broadcast_to(_grid_np(blink, 5, 5), (runs, 5, 5)).copy()
    for alpha in (0.9, 0.99):
        st = Streams(run_seeds(int(alpha * 1000), runs))
        res = L.advance(g, st, alpha)
        anteil = float((res == senkrecht).all(axis=(1, 2)).mean())
        erw = alpha ** 4
        se = (erw * (1 - erw) / runs) ** 0.5
        assert abs(anteil - erw) < 5 * se, (alpha, anteil, erw)


def test_alpha_eins_gleich_synchron_und_alpha_null_aendert_nichts():
    st = Streams(run_seeds(8, 5))
    g = L.random_start(st, 16, 0.3)
    assert (L.advance(g, Streams(run_seeds(9, 5)), 1.0) == L.life_step(g)).all()
    assert (L.advance(g, Streams(run_seeds(9, 5)), 0.0) == g).all()
    a = L.simulate("alpha", 16, run_seeds(3, 4), 60, 0.3, 1.0)
    b = L.simulate("synchron", 16, run_seeds(3, 4), 60, 0.3)
    assert (a.final == b.final).all() and (a.frozen_t == b.frozen_t).all()


def test_synchrone_fixpunkte_sind_fuer_jedes_alpha_absorbierend():
    block = {(1, 1), (1, 2), (2, 1), (2, 2)}
    g = np.broadcast_to(_grid_np(block, 8, 8), (20, 8, 8)).copy()
    assert L.is_frozen(g).all()
    for alpha in (0.3, 0.9):
        st = Streams(run_seeds(4, 20))
        for _ in range(5):
            g2 = L.advance(g, st, alpha)
            assert (g2 == g).all()


def test_sequentielle_durchlaeufe_gleich_schleifenreferenz():
    n = 6
    nbr = L.neighbor_table(n)
    st = Streams(run_seeds(12, 4))
    g0 = L.random_start(st, n, 0.4)
    # feste Reihenfolge
    flat = g0.reshape(4, -1).copy()
    L.sweep_sequential(flat, nbr, None)
    for r in range(4):
        erw = refs.life_sequential(refs.to_cells(g0[r].tolist()), n, n, [(i, j) for i in range(n) for j in range(n)])
        assert flat[r].reshape(n, n).tolist() == refs.to_grid(erw, n, n)
    # zufällige Reihenfolge je Lauf
    order = st.permutations(n * n)
    flat = g0.reshape(4, -1).copy()
    L.sweep_sequential(flat, nbr, order)
    for r in range(4):
        erw = refs.life_sequential(refs.to_cells(g0[r].tolist()), n, n, [(int(c) // n, int(c) % n) for c in order[r]])
        assert flat[r].reshape(n, n).tolist() == refs.to_grid(erw, n, n)


def test_nachbartabelle_hat_acht_verschiedene_nachbarn_ab_n_3():
    for n in (3, 4, 7):
        nb = L.neighbor_table(n)
        assert nb.shape == (n * n, 8)
        for c in range(n * n):
            assert c not in nb[c] and len(set(nb[c].tolist())) == 8


# ------------------------------------------------------------------------------------------------ Gleiter-Erkennung
def _glider_phasen():
    cells = refs.pattern([".O.", "..O", "OOO"], 3, 3)
    phasen = []
    for _ in range(4):
        phasen.append(set(cells))
        cells = refs.life_loop(cells, 12, 12)
    return phasen


def _lagen(cells):
    """Alle Drehungen und Spiegelungen einer Zellmenge."""
    out = []
    cur = list(cells)
    for _ in range(4):
        cur = [(j, -i) for i, j in cur]
        out.append(cur)
        out.append([(i, -j) for i, j in cur])
    return out


def test_gleiter_erkennung_alle_phasen_drehungen_spiegelungen():
    n = 14
    zaehler = 0
    for phase in _glider_phasen():
        for lage in _lagen(phase):
            mi = min(i for i, _ in lage)
            mj = min(j for _, j in lage)
            g = np.zeros((n, n), dtype=np.uint8)
            for i, j in lage:
                g[(i - mi + 4) % n, (j - mj + 4) % n] = 1
            assert L.has_glider(g)
            zaehler += 1
    assert zaehler == 32


def test_gleiter_erkennung_ueber_den_torusrand():
    n = 12
    for lage in _lagen(_glider_phasen()[1]):
        mi = min(i for i, _ in lage)
        mj = min(j for _, j in lage)
        g = np.zeros((n, n), dtype=np.uint8)
        for i, j in lage:
            g[(i - mi + n - 1) % n, (j - mj + n - 2) % n] = 1  # liegt auf dem Rand und läuft über ihn
        assert L.has_glider(g)


@pytest.mark.parametrize("name,cells", [
    ("Blinker waagerecht", {(2, 2), (2, 3), (2, 4)}), ("Blinker senkrecht", {(2, 2), (3, 2), (4, 2)}), ("Block", {(2, 2), (2, 3), (3, 2), (3, 3)}),
    ("Boot", {(2, 2), (2, 3), (3, 2), (3, 4), (4, 3)}), ("Bienenstock", {(2, 3), (2, 4), (3, 2), (3, 5), (4, 3), (4, 4)}),
    ("leer", set()), ("eine Zelle", {(3, 3)}), ("fünf getrennte Zellen", {(1, 1), (1, 4), (4, 1), (4, 4), (7, 7)}),
])
def test_gleiter_erkennung_keine_anderen_muster(name, cells):
    g = np.zeros((12, 12), dtype=np.uint8)
    for i, j in cells:
        g[i, j] = 1
    assert not L.has_glider(g), name


def test_gleiter_erkennung_nachbarschaft_und_ferne_zellen():
    g = np.zeros((16, 16), dtype=np.uint8)
    for i, j in refs.pattern([".O.", "..O", "OOO"], 3, 3):
        g[i, j] = 1
    g[12, 12] = 1  # ferne Zelle: der Gleiter bleibt ein Gleiter
    assert L.has_glider(g)
    g[6, 6] = 1  # berührt den Gleiter diagonal (8-Zusammenhang): Gruppe aus 6 Zellen, zählt nicht
    assert not L.has_glider(g)


# ------------------------------------------------------------------------------------------------ Tori
def test_torus_nachfolger_gegen_schleife_und_perioden_gegen_pfadverfolgung():
    f = T.successors(3, 5, "life")
    rng = Streams(run_seeds(1, 1))
    for k in rng.integers(300, 1 << 15)[0]:
        cells = {(c // 5, c % 5) for c in range(15) if (int(k) >> c) & 1}
        assert sum(1 << (i * 5 + j) for i, j in refs.life_loop(cells, 3, 5)) == int(f[k])
    assert T.states_per_period(f) == refs.perioden_pfad(f.tolist()) == {1: 32768}


def test_torus_4x4_von_hand_und_beide_verfahren():
    f = T.successors(4, 4, "life")
    rng = Streams(run_seeds(2, 1))
    for k in rng.integers(300, 1 << 16)[0]:
        cells = {(c // 4, c % 4) for c in range(16) if (int(k) >> c) & 1}
        assert sum(1 << (i * 4 + j) for i, j in refs.life_loop(cells, 4, 4)) == int(f[k])
    erw = {1: 56328, 2: 3896, 4: 64, 8: 5248}
    assert T.states_per_period(f) == refs.perioden_pfad(f.tolist()) == erw
    assert sum(erw.values()) == 65536


def test_torus_majoritaet_gegen_definition():
    f = T.successors(3, 4, "majority")
    for k in range(0, 1 << 12, 37):
        x = [[(k >> (i * 4 + j)) & 1 for j in range(4)] for i in range(3)]
        neu = 0
        for i in range(3):
            for j in range(4):
                s = x[i][j] + x[(i - 1) % 3][j] + x[(i + 1) % 3][j] + x[i][(j - 1) % 4] + x[i][(j + 1) % 4]
                neu |= (1 if s >= 3 else 0) << (i * 4 + j)
        assert int(f[k]) == neu


# ------------------------------------------------------------------------------------------------ Dichteklassifikation
def test_elementare_regeln_gleich_wolfram_nummer_listen():
    rng = Streams(run_seeds(3, 1))
    for n in (7, 9, 11, 13):
        for _ in range(100):
            x = tuple(int(b) for b in (rng.random(n)[0] < 0.5))
            xi = np.array([refs.tupel_zu_int(x)], dtype=np.int64)
            for regel in (184, 232, 110, 30, 90, 0, 255):
                assert int(D.eca_next(xi, regel, n)[0]) == refs.tupel_zu_int(refs.eca_list(x, regel)), (n, regel)
            assert sum(refs.eca_list(x, 184)) == sum(x)  # Regel 184 erhält die Zahl der Einsen


def test_regel_184_und_232_von_hand():
    assert refs.eca_list((0, 1, 1, 0, 0, 0, 0), 184) == (0, 1, 0, 1, 0, 0, 0)
    assert refs.eca_list((0, 1, 1, 0, 0, 0, 0), 232) == (0, 1, 1, 0, 0, 0, 0)
    assert refs.eca_list((0, 0, 1, 0, 0, 0, 0), 232) == (0,) * 7


@pytest.mark.parametrize("n", [7, 9, 11])
def test_paartabelle_gleich_listenverfahren(n):
    assert D.pair_table(n) == refs.tabelle_listen(n)


def test_kleinstes_paar_und_handprobe():
    for n in (7, 9, 11, 13, 15):
        tab = D.pair_table(n)
        assert D.smallest_pair(tab) == ((n - 3) // 2, (n - 1) // 2)
        h = (n - 1) // 2
        assert tab[h] == h and tab[0] is None  # Handprobe-Paar ((n-1)/2, (n+1)/2) klassifiziert alle, aber (n-1)/2 reicht
        assert D.pair_correct(n, h, h + 1) == 1 << n
        assert D.pair_correct(n, 0, n + 1) < 1 << n


def test_beispielzustand_1101001():
    x = (1, 1, 0, 1, 0, 0, 1)
    ab = [x]
    for _ in range(3):
        ab.append(refs.eca_list(ab[-1], 184))
    for _ in range(4):
        ab.append(refs.eca_list(ab[-1], 232))
    assert ab[-1] == (1,) * 7
    arr = np.array([refs.tupel_zu_int(x)], dtype=np.int64)
    for _ in range(3):
        arr = D.eca_next(arr, 184, 7)
    for _ in range(4):
        arr = D.eca_next(arr, 232, 7)
    assert int(arr[0]) == (1 << 7) - 1


def test_einzelregeln_n7_grosszuegig_und_streng_gegen_tupelrechnung():
    erg = D.single_rules(7)
    assert erg["generous_solving"] == [122, 126, 129, 161] and erg["strict_solving"] == []
    assert erg["strict"]["best"] == 65
    for regel in list(range(0, 256, 3)) + [122, 126, 129, 161, 184, 232, 254]:
        gen, streng = refs.regel_kriterien(regel, 7)
        assert (gen, streng) == (erg["generous_counts"][regel], erg["strict_counts"][regel]), regel
        assert streng <= gen


def test_einzelregeln_n9_keine_loest_die_aufgabe():
    erg = D.single_rules(9)
    assert erg["generous_solving"] == [] and erg["strict_solving"] == []
    for regel in (122, 161, 232, 254, 255, 184):
        assert refs.regel_kriterien(regel, 9) == (erg["generous_counts"][regel], erg["strict_counts"][regel])


def test_notwendig_000_nach_0_und_111_nach_1_fuer_streng():
    """Streng braucht, dass 'alles 0' und 'alles 1' stehen bleiben (Bit 0 = 0, Bit 7 = 1 der Wolfram-Nummer)."""
    erg = D.single_rules(7)
    for regel, anzahl in enumerate(erg["strict_counts"]):
        if (regel & 1) or not (regel >> 7) & 1:
            assert anzahl < 128


def test_gkl_schritt_gleich_listen():
    rng = Streams(run_seeds(4, 1))
    for n in (13, 21, 51):
        for _ in range(20):
            x = (rng.random(n)[0] < 0.5).astype(np.uint8)
            assert D.gkl_step(x[None, :])[0].tolist() == list(refs.gkl_list(tuple(int(b) for b in x)))
    assert refs.gkl_list((1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)) == (1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)


def test_array_regel_184_232_gleich_ganzzahlfassung():
    rng = Streams(run_seeds(5, 1))
    for n in (11, 51):
        x = (rng.random(n * 30)[0] < 0.5).astype(np.uint8).reshape(30, n)
        for z in x:
            t = tuple(int(b) for b in z)
            assert D.rule184_step(z[None, :])[0].tolist() == list(refs.eca_list(t, 184))
            assert D.majority_step(z[None, :])[0].tolist() == list(refs.eca_list(t, 232))


# ------------------------------------------------------------------------------------------------ Goles
def test_energieformel_gegen_direkte_differenz():
    zaehl = 0
    for w, th in itertools.islice(refs.nets_all(3, (-1, 0, 1)), 400):
        for x in itertools.product((0, 1), repeat=3):
            for regel in ("A", "B"):
                for i in range(3):
                    neu = refs.cell_new(w, th, x, i, regel)
                    d = neu - x[i]
                    y = list(x)
                    y[i] = neu
                    s = sum(w[i][j] * x[j] for j in range(3)) - th[i]
                    direkt = refs.energie2(w, th, y) - refs.energie2(w, th, x)
                    assert direkt == -2 * d * s - w[i][i] * d * d
                    zaehl += 1
    assert zaehl == 400 * 8 * 2 * 3


def test_energie_funktion_gleich_liste():
    nets = list(itertools.islice(refs.nets_all(3, (-1, 0, 1)), 50))
    for w, th in nets:
        for x in itertools.product((0, 1), repeat=3):
            assert G.energy2(np.array(w), np.array(th), np.array(x)) == refs.energie2(w, th, x)


def _liste_netz(w, th):
    return [[int(v) for v in row] for row in w], tuple(int(v) for v in th)


def test_parallel_und_sequentiell_gleich_listenverfahren_auf_zufallsnetzen():
    for diag in ("zero", "nonneg", "neg", "allneg"):
        for regel in ("A", "B"):
            st = Streams(run_seeds(31, 60))
            w, th = G.make_nets(st, 4, 0.7, diag)
            x0 = st.below_threshold(4, 0.5).astype(np.int32)
            burn = 2 * 16 + 16
            per = G.parallel_periods(w, th, x0, regel, burn)
            conv, _ = G.sequential(w, th, x0, regel, 100, None)
            for k in range(60):
                wl, thl = _liste_netz(w[k], th[k])
                x = tuple(int(b) for b in x0[k])
                for _ in range(burn):
                    x = refs.par_step(wl, thl, x, regel)
                p = refs.cycle_len(lambda z: refs.par_step(wl, thl, z, regel), x)
                assert (per[k] == p) or (p > 8 and per[k] == 0), (diag, regel, k)
                sq = refs.cycle_len(lambda z: refs.seq_sweep(wl, thl, z, regel, (0, 1, 2, 3)), tuple(int(b) for b in x0[k]))
                assert (conv[k] >= 0) == (sq == 1), (diag, regel, k)


def test_netze_n3_vollstaendig_gegen_listenverfahren_stichprobe():
    w3, t3 = G.enumerate_nets(3, (-1, 0, 1))
    assert len(w3) == 19683
    nonneg = (np.einsum("kii->ki", w3) >= 0).all(axis=1)
    assert int(nonneg.sum()) == 5832
    rng = Streams(run_seeds(77, 1))
    auswahl = np.unique(rng.integers(300, len(w3))[0])
    for regel in ("A", "B"):
        pm, fx = G.all_states_check(w3[auswahl], t3[auswahl], regel, (0, 1, 2))
        for k, idx in enumerate(auswahl):
            wl, thl = _liste_netz(w3[idx], t3[idx])
            pmax = max(refs.cycle_len(lambda z: refs.par_step(wl, thl, z, regel), x) for x in itertools.product((0, 1), repeat=3))
            fixiert = all(refs.cycle_len(lambda z: refs.seq_sweep(wl, thl, z, regel, (0, 1, 2)), x) == 1 for x in itertools.product((0, 1), repeat=3))
            assert pmax == pm[k] and fixiert == bool(fx[k])


def test_ein_knoten_negatives_gewicht_gibt_zweierzyklus_von_hand():
    w, th = [[-1]], (0,)
    assert [refs.par_step(w, th, (x,), "A") for x in (0, 1)] == [(1,), (0,)]
    assert refs.cycle_len(lambda z: refs.seq_sweep(w, th, z, "A", (0,)), (0,)) == 2
