"""Zufallsströme: vektorisierter SplitMix64 gegen die Skalarklasse, Unabhängigkeit der Läufe, Kopie der Vorlage."""

from pathlib import Path

import numpy as np
import pytest

import sya_stream as S
from sya_rng import SplitMix64


def test_vektorisierte_werte_gleich_der_skalarklasse():
    seeds = [0, 5, 99, 2**63 + 12345, 2**64 - 1]
    s = S.Streams(seeds)
    a = s.u64(40)
    b = s.u64(25)  # zweiter Zug setzt die Folge fort
    for r, seed in enumerate(seeds):
        g = SplitMix64(seed)
        alle = [g.next_u64() for _ in range(65)]
        assert [int(v) for v in a[r]] == alle[:40]
        assert [int(v) for v in b[r]] == alle[40:]


def test_gleitkommawert_und_schwelle_gleich_skalar():
    s = S.Streams([7, 8])
    u = s.bits53(300)
    for r, seed in enumerate([7, 8]):
        g = SplitMix64(seed)
        for k in range(300):
            x = g.random()
            assert u[r, k] / float(1 << 53) == x
            for p in (0.0, 0.3, 0.8800000000000001, 0.999, 1.0):
                assert (u[r, k] < S.threshold(p)) == (x < p), (r, k, p)


def test_schwelle_randfaelle():
    assert S.threshold(0.0) == 0 and S.threshold(-1.0) == 0
    assert S.threshold(1.0) == 1 << 53 and S.threshold(2.0) == 1 << 53
    assert S.threshold(0.5) == 1 << 52  # exakt: 0,5 * 2^53


def test_ein_lauf_haengt_nicht_von_den_anderen_ab():
    seeds = S.run_seeds(42, 6)
    voll = S.Streams(seeds).u64(30)
    for r in range(6):
        allein = S.Streams([seeds[r]]).u64(30)
        assert (allein[0] == voll[r]).all()
    # Läufe herausnehmen ändert die Folge der übrigen nicht
    s = S.Streams(seeds)
    s.u64(10)
    s.keep(np.array([True, False, True, False, False, True]))
    rest = s.u64(5)
    for k, r in enumerate((0, 2, 5)):
        assert (voll[r][10:15] == rest[k]).all()
        assert (S.Streams([seeds[r]]).u64(15)[0][10:] == rest[k]).all()


def test_run_seeds_stabil_und_verschieden():
    a = S.run_seeds(1, 50)
    assert a == S.run_seeds(1, 50) and len(set(a)) == 50
    assert S.run_seeds(1, 3) == a[:3]  # Lauf r bekommt immer denselben Zufalls-Seed


def test_permutationen_ganzzahlen_und_exakte_auswahl():
    s = S.Streams(S.run_seeds(3, 4))
    perm = s.permutations(17)
    assert all(sorted(row) == list(range(17)) for row in perm.tolist())
    v = s.integers(500, 3)
    assert set(np.unique(v)) <= {0, 1, 2} and len(np.unique(v)) == 3
    ex = s.choose_exact(11, 6)
    assert ex.sum(axis=1).tolist() == [6] * 4


def test_ganzzahlen_gleich_skalar_below():
    s = S.Streams([11])
    v = s.integers(50, 7)[0]
    g = SplitMix64(11)
    assert [g.below(7) for _ in range(50)] == v.tolist()


def test_zufallszahlen_sind_gleichverteilt_grob():
    s = S.Streams(S.run_seeds(9, 4))
    x = s.random(50000)
    assert abs(x.mean() - 0.5) < 0.005 and 0.0 <= x.min() and x.max() < 1.0
    assert abs((s.below_threshold(50000, 0.3)).mean() - 0.3) < 0.01


def test_kopie_der_vorlage_stimmt_falls_vorhanden():
    quelle = Path(__file__).resolve().parents[2] / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not quelle.is_file():
        pytest.skip("Vorlage nicht vorhanden (Demo einzeln ausgecheckt)")
    kopie = Path(__file__).resolve().parent.parent / "sya_rng.py"
    assert kopie.read_bytes().replace(b"\r\n", b"\n") == quelle.read_bytes().replace(b"\r\n", b"\n")
