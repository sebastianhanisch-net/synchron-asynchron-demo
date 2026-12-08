"""Claims: jede Zahl in README und App ist hier nachgerechnet.

Drei Schichten:
1. Die Zahlen der README und der App kommen aus `sya_text` (aus den eingefrorenen Tabellen); die README nennt sie wörtlich (Abschnitt „README“).
2. Die Tabellen werden an Stichproben aus der Rechnung geprüft (Abschnitt „Tabellen gegen Neurechnung“); `tools/sya_make_tables.py --check` rechnet alle Blöcke nach.
3. Aussagen über die Tabellen (Absolutaussagen mit Gegenprobe, Kriterien aus dem Skriptkopf) stehen als eigene Tests.
Plattformabhängiges (Laufzeit) wird nicht geprüft; Läufe, die Anteile messen, nur als Band."""

import importlib.util
import math
import re
from pathlib import Path

import pytest

import refs
import sya_constants as C
import sya_density as D
import sya_evaluation as ev
import sya_goles as G
import sya_life as L
import sya_text as X
import sya_torus as T
from sya_stream import Streams, run_seeds
from sya_tables import load_tables

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
TAB = load_tables()
spec = importlib.util.spec_from_file_location("sya_make_tables", ROOT / "tools" / "sya_make_tables.py")
MT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MT)  # setzt nur Pfade und Konstanten; rechnet nichts


def _in(text: str) -> bool:
    return text in README


# ================================================================================================ Schicht 3: Absolutaussagen mit Gegenprobe
def test_goles_parallel_nie_ueber_periode_2_in_allen_zeilen():
    f = X.goles_facts(TAB)
    assert f["g_rows"] == 26 and f["g_rows_parallel_ok"] == 26
    assert all(r["longer"] == 0 for r in TAB["goles"]["diag_rows"])  # auch bei negativer Diagonale


def test_goles_sequentiell_nichtnegative_diagonale_alle_zeilen_fixpunkt_ohne_energieanstieg():
    f = X.goles_facts(TAB)
    assert f["g_nonneg_rows"] == 20 and f["g_nonneg_ok"] == 20


def test_goles_gegenprobe_negative_diagonale_hat_gegenfaelle_regel_b_nicht():
    f = X.goles_facts(TAB)
    for diag in ("neg", "allneg"):
        assert all(x < 2000 for x in f[f"g_{diag}_A_fixed"]) and all(x < 2000 for x in f[f"g_{diag}_A_random"])  # Gegenfälle: Test verlangt > 0
        assert f[f"g_{diag}_B_all"] and f[f"g_{diag}_parallel_longer"] == 0
    assert all(a > b for a, b in zip(f["g_neg_A_fixed"], f["g_allneg_A_fixed"]))  # durchweg −1 ist der härtere Gegenfall


def test_enum3_gegenfaelle_nur_bei_negativer_diagonale():
    f = X.goles_facts(TAB)
    assert f["e3_nets"] == 19683 and f["e3_period"] == 2
    assert f["e3_A_nonneg_bad"] == 0 and f["e3_A_neg_bad"] > 0 and f["e3_B_bad"] == 0
    assert f["e3_allneg_nets"] == 729 and f["e3_allneg_bad"] > 0
    assert f["e4_nets"] == 59049 and f["e4_bad"] == 0 and f["e4_period"] == 2


def test_life_erfuellt_goles_nicht_aber_die_mehrheitsregel_schon():
    t = X.goles_facts(TAB)
    assert set(t["torus_4x4"]["life_periods"]) == {"1", "2", "4", "8"}
    assert set(t["torus_4x5"]["life_periods"]) == {"1", "2", "4", "5", "6", "8", "10"}
    for key in ("3x5", "4x4", "4x5"):
        tor = t[f"torus_{key}"]
        assert set(tor["majority_periods"]) <= {"1", "2"}
        assert tor["majority_fixed_order_fixpoints"] == tor["states"]
        assert sum(tor["life_periods"].values()) == sum(tor["majority_periods"].values()) == tor["states"]


def test_dichteaufgabe_streng_keine_regel_grosszuegig_nur_bei_n7():
    f = X.density_facts(TAB)
    assert all(f["d_strict_none"].values())
    assert f["d_generous_solving"][7] == [122, 126, 129, 161]
    assert all(f["d_generous_solving"][n] == [] for n in (9, 11, 13, 15))
    assert f["d_strict_best7"] == 65 and f["d_generous_best15"] == 32483


def test_kleinstes_paar_ist_n_minus_3_halbe_und_n_minus_1_halbe_handpaar_ist_nicht_minimal():
    f = X.density_facts(TAB)
    assert f["d_smallest_formula"] and f["d_hand_all"]
    for n in f["d_sizes"]:
        t1, t2 = f["d_smallest"][n]
        assert (t1, t2) < ((n - 1) // 2, (n + 1) // 2)  # das Handpaar ist größer
        tab = {int(k): v for k, v in TAB["density"]["exact"][str(n)]["table"].items()}
        assert all(tab[t] is None for t in range(t1))  # kleineres t1 gelingt bis N + 1 nicht
        assert all(tab[t] == t2 for t in range(t1, n + 1))  # ab dem kleinsten t1 bleibt t2 gleich


def test_stichprobe_paar_immer_richtig_gkl_nicht_und_rauschen_senkt_den_erfolg_stetig():
    f = X.density_facts(TAB)
    for n, r in f["d_sample"].items():
        assert r["pair_bernoulli"] == r["runs"] == r["pair_knapp"]
        assert 0.75 < r["gkl_bernoulli"] / r["runs"] < 0.90
    succ = [r["success"] for r in f["d_noise"]]
    assert succ[0] == f["d_noise"][0]["runs"] and succ == sorted(succ, reverse=True) and succ[-1] < succ[0] * 0.01


def test_gleiter_ohne_stoerung_bleibt_mit_rauschen_oder_takt_nimmt_er_ab():
    gl = TAB["glider"]
    a = {r["alpha"]: r["with_glider"] for r in gl["alpha"]}
    assert a[1.0] == [gl["runs"]] * len(a[1.0])
    final = [a[x][-1] for x in (1.0, 0.999, 0.99, 0.95, 0.9)]
    assert final == sorted(final, reverse=True) and final[2] > 0  # bei α = 0,99 überleben einzelne Gleiter (Untergrenze α^400 = 1,8 %)
    nz = {r["eps"]: r["with_glider"] for r in gl["noise"]}
    assert nz[0.0][-1] == gl["runs"]
    vals = [nz[e][-1] for e in sorted(nz)]
    assert vals == sorted(vals, reverse=True) and vals[-1] > 0  # stetiger Verlust, auch bei ε = 10⁻³ lebt noch ein Teil


def test_gleiter_naeherung_und_messung_sind_nebeneinander_nicht_gleich():
    """α^(4t) ist eine Untergrenze (Wahrscheinlichkeit, dass die synchrone Bahn unbeschädigt bleibt): bei α = 0,99 und t = 100 liegt die Messung über ihr (ein beschädigter Gleiter kann überleben)."""
    gl = TAB["glider"]
    r = next(x for x in gl["alpha"] if x["alpha"] == 0.99)
    assert r["with_glider"][-1] / gl["runs"] > ev.glider_approx(0.99, 100)


# ================================================================================================ Schicht 2: Tabellen gegen Neurechnung
def test_tabelle_torus_klein_gleich_neurechnung_unabhaengiges_verfahren():
    assert MT._norm(MT.block_torus_small()) == TAB["torus_small"]
    for h, w in ((3, 5), (4, 4)):
        f = refs.torus_nachfolger_schleife(h, w)
        assert {str(k): v for k, v in refs.perioden_pfad(f).items()} == TAB["torus_small"][f"{h}x{w}"]["life_periods"]


def test_tabelle_torus_4x5_gleich_neurechnung():
    assert MT._norm(MT.block_torus_45()) == TAB["torus_45"]


def test_tabelle_enum3_gleich_neurechnung():
    assert MT._norm(MT.block_enum3()) == TAB["enum3"]


def test_tabelle_dichte_exakt_n_bis_11_und_einzelregeln_gleich_neurechnung():
    for n in (7, 9, 11):
        tab = D.pair_table(n)
        assert {str(k): v for k, v in tab.items()} == TAB["density"]["exact"][str(n)]["table"]
    for n in (7, 9, 11):
        r = D.single_rules(n)
        rec = TAB["density"]["single"][str(n)]
        assert r["strict_solving"] == rec["strict_solving"] and r["generous_solving"] == rec["generous_solving"]
        assert r["strict_counts"] == rec["strict_counts"] and r["generous_counts"] == rec["generous_counts"]


def test_tabelle_dichte_stichprobe_und_rauschen_gleich_neurechnung_ein_eintrag_je_art():
    runs = 10000
    n = 51
    ni = C.D_NS_OPTIONS.index(n)
    ok = D.classify_sample(Streams(run_seeds(MT.SEEDS["density_sample"] + 10 * ni + 5, runs)), n, "bernoulli", "gkl", 0.0)
    assert round(ok * runs) == TAB["density"]["sample"][str(n)]["gkl_bernoulli"]
    ok = D.classify_sample(Streams(run_seeds(MT.SEEDS["density_noise"] + 4, runs)), 51, "knapp", "pair", 1e-2, 25, 26)
    assert round(ok * runs) == TAB["density"]["noise"][4]["success"]


def test_tabelle_goles_zeilen_gleich_neurechnung_ausgewaehlte():
    rows = TAB["goles"]["rows"]
    # Fall 0: n = 10, Dichte 0,2, Diagonale 0 (Regel A: Index 0, Regel B: Index 1)
    for ri, rule in enumerate(("A", "B")):
        seeds = run_seeds(MT.SEEDS["goles"] + ri, 2000)
        rnd = G.evaluate(10, 0.2, "zero", rule, "random", 2000, seeds)
        fix = G.evaluate(10, 0.2, "zero", rule, "fixed", 2000, seeds)
        row = rows[ri]
        assert (row["p1"], row["p2"], row["longer"], row["random_fixed"], row["random_increased"], row["fixed_fixed"], row["fixed_increased"]) == (
            rnd["p1"], rnd["p2"], rnd["longer"], rnd["fixed"], rnd["increased"], fix["fixed"], fix["increased"])
    # eine Gegenprobe: n = 10, Dichte 0,5, durchweg −1, Regel A (Index 2·2 + 2·... in diag_rows: di = 1, gi = 1, ri = 0)
    di, gi, ri = 1, 1, 0
    seeds = run_seeds(MT.SEEDS["goles_diag"] + 100 * di + 10 * gi + ri, 2000)
    fix = G.evaluate(10, 0.5, "allneg", "A", "fixed", 2000, seeds)
    ref = next(r for r in TAB["goles"]["diag_rows"] if (r["dens"], r["diag"], r["rule"]) == (0.5, "allneg", "A"))
    assert (ref["fixed_fixed"], ref["fixed_increased"]) == (fix["fixed"], fix["increased"])


def test_tabelle_gleiter_gleich_neurechnung_eine_zeile_je_art():
    gl = TAB["glider"]
    ai = 2  # α = 0,99
    times, shares = L.glider_survival(64, run_seeds(MT.SEEDS["glider"] + ai, 500), 100, 0.99, 0.0)
    assert [round(s * 500) for s in shares] == gl["alpha"][ai]["with_glider"] and times == gl["alpha"][ai]["times"]
    ei = 3  # ε = 10⁻⁴
    times, shares = L.glider_survival(64, run_seeds(MT.SEEDS["glider"] + 100 + ei, 500), 100, 1.0, 1e-4)
    assert [round(s * 500) for s in shares] == gl["noise"][ei]["with_glider"]


@pytest.mark.parametrize("n,ai,runs", [(64, 7, 12), (128, 6, 6), (64, 2, 3)])
def test_tabelle_alpha_zellen_praefix_gleich_neurechnung(n, ai, runs):
    stored = TAB["alpha"][str(n)]["cells"][f"{C.TABLE_ALPHAS[ai]:.2f}"]
    new = MT._norm(MT.alpha_cell(n, ai, runs=runs))
    assert new["frozen_t"] == stored["frozen_t"][:runs]
    assert {c: v[:runs] for c, v in stored["live_at"].items()} == new["live_at"]
    assert new["master_seed"] == stored["master_seed"]


def test_zell_alpha_zaehlung_regel_184_erhaelt_die_einsen_nicht():
    changed, total = D.zell_alpha_count(7)
    assert total == 16384 and 0 < changed < total
    # Gegenprobe gegen die Tupel-Rechnung
    n = 7
    count = 0
    for s in range(1 << n):
        x = refs.int_zu_tupel(s, n)
        new = refs.eca_list(x, 184)
        for sel in range(1 << n):
            y = tuple(new[i] if (sel >> i) & 1 else x[i] for i in range(n))
            count += sum(y) != sum(x)
    assert count == changed


# ================================================================================================ Schicht 1: README und App nennen die Zahlen
def test_readme_nennt_die_goles_zahlen():
    f = X.goles_facts(TAB)
    for text in (f"{f['g_rows_parallel_ok']} von {f['g_rows']}", f"{f['g_nonneg_ok']} von {f['g_nonneg_rows']}", ev.thousands(f["e3_nets"]), ev.thousands(f["e3_A_neg_bad"]),
                 f"{f['e3_allneg_bad']} von {f['e3_allneg_nets']}", ev.thousands(f["e4_nets"])):
        assert _in(text), text
    for diag in ("neg", "allneg"):
        assert _in(", ".join(ev.thousands(x) for x in f[f"g_{diag}_A_fixed"])), diag
    tor = f["torus_4x5"]
    assert _in(ev.thousands(tor["life_periods"]["1"])) and _in(ev.thousands(tor["life_periods"]["10"]))
    assert _in(ev.thousands(f["torus_4x4"]["life_fixed_order_fixpoints"])) and _in(ev.thousands(tor["life_fixed_order_fixpoints"]))


def test_readme_nennt_die_dichteaufgaben_zahlen():
    f = X.density_facts(TAB)
    n = TAB["density"]["noise"]
    for r in n:
        assert _in(ev.pct(r["success"] / r["runs"], 1)), r
    for size in ("51", "101", "149", "301"):
        r = f["d_sample"][size]
        assert _in(ev.pct(r["gkl_bernoulli"] / r["runs"], 1)), size
    assert _in(ev.thousands(f["d_strict_best7"])) and _in(ev.thousands(f["d_generous_best15"]))
    assert _in("(122, 126, 129, 161)") or _in("122, 126, 129, 161")
    assert _in("(2, 3)") and _in("(8, 9)")


def test_readme_nennt_die_gleiter_zahlen():
    f = X.glider_facts(TAB)
    for key in ("gl_alpha_0.999", "gl_alpha_0.99", "gl_alpha_0.95", "gl_alpha_0.9"):
        assert _in(f"{f[key]} von {f['gl_runs']}") or _in(ev.pct(f[key] / f["gl_runs"], 1)), key
    for key in ("gl_eps_0.0001", "gl_eps_0.001"):
        assert _in(ev.pct(f[key] / f["gl_runs"], 1)), key
    assert _in(ev.pct(ev.glider_approx(0.99, 100), 1)) and _in(ev.pct(ev.glider_approx(0.999, 100), 1))


def test_readme_alpha_tabelle_zeilen_gleich_tabelle():
    c64 = {r["alpha"]: r for r in ev.alpha_curve(TAB, 64, 16000)}
    c128 = {r["alpha"]: r for r in ev.alpha_curve(TAB, 128, 16000)}
    for a in C.TABLE_ALPHAS:
        r, s = c64[a], c128[a]
        zeile = f"| {ev.de(a)} | {r['dense_n']} / {r['frozen_n']} / {r['sparse_n']} | {s['dense_n']} / {s['frozen_n']} / {s['sparse_n']} |"
        assert _in(zeile), zeile


def test_readme_kernfrage_und_mitte_und_spannweite_gleich_rechnung():
    kind, text = X.verdict_core(TAB)
    for absatz in text.split("\n\n"):
        assert _in(absatz), absatz
    af = X.alpha_facts(TAB)
    assert _in(f"{ev.de(af['mid_64'], 3)} (N = 64), {ev.de(af['mid_128'], 3)} (N = 128)")
    assert _in(f"{ev.de(af['plateau_top_64'])} bis {ev.de(af['low_64'])} (N = 64), {ev.de(af['plateau_top_128'])} bis {ev.de(af['low_128'])} (N = 128)")
    assert X.threshold_named(TAB)
    # größte Änderung der Stationarität, im Abschnitt „Befunde und Korrekturen“
    for n in C.TABLE_N:
        worst = max(abs(s["delta"]) for s in af[f"stat_{n}"])
        assert _in(ev.de(worst, 3)), (n, worst)
        assert worst <= C.STATIONARY_TOL
    assert _in(ev.de(abs(af["mid_64"] - af["mid_128"]), 3))
    # Abhängigkeit der Mitte von der Dichteschwelle (0,04 / 0,10 / 0,16): die README nennt die Spannen aus der Rechnung
    for n in C.TABLE_N:
        mids = {thr: ev.middle([(r["alpha"], r["dicht"]) for r in ev.alpha_curve(TAB, n, 16000, thr)]) for thr in X.MITTE_SCHWELLEN}
        assert mids[0.04] > mids[0.10] > mids[0.16]
        assert af[f"mid_range_{n}"] == (mids[0.16], mids[0.04])
        assert _in(f"zwischen {ev.de(mids[0.16], 3)} und {ev.de(mids[0.04], 3)} ({'N = ' + str(n)})"), n
    # Mitte mit dem Anteil eingefroren = ½ als Maß (die README nennt sie neben der Mitte nach dem Anteil dicht)
    fz = {n: ev.middle([(r["alpha"], 1 - r["eingefroren"]) for r in ev.alpha_curve(TAB, n, 16000)]) for n in C.TABLE_N}
    assert _in(f"{ev.de(fz[64], 3)} (N = 64) und {ev.de(fz[128], 3)} (N = 128)") and _in(ev.de(abs(fz[64] - fz[128]), 3))


def test_readme_goles_handprobe_zahlen():
    rows = {(r["n"], r["dens"], r["diag"], r["rule"]): r for r in TAB["goles"]["rows"]}
    assert _in(f"**{rows[(10, 0.5, 'zero', 'A')]['p2']}** Zweierzyklen")
    for dens in (0.2, 0.9):
        assert _in(f"{ev.de(dens, 1)}: {rows[(10, dens, 'zero', 'A')]['p2']}"), dens


def test_readme_zell_alpha_und_stationaritaet_im_text():
    changed, total = D.zell_alpha_count(7)
    assert _in(f"{ev.thousands(changed)} von {ev.thousands(total)}")
    for text in X.limits_rows(TAB):
        assert "TODO" not in " ".join(text)


def test_zahlen_der_app_grenzentabelle_stehen_auch_in_der_readme():
    muster = re.compile(r"\d{1,3}(?: \d{3})+|\d+,\d+ %|\d+,\d+|\d+ %")
    for annahme, folge, _wo in X.limits_rows(TAB):
        for zahl in muster.findall(folge):
            assert _in(zahl), (annahme, zahl)


def test_readme_hat_keine_platzhalter_und_endet_mit_dem_footer():
    assert "TODO" not in README and "[[" not in README
    assert README.rstrip().endswith("[Interaktive Demos](https://sebastianhanisch.net/demos.html).")


def test_readme_testzahl_stimmt_mit_der_suite_ueberein():
    m = re.search(r"\*\*(\d+) Tests\*\*", README)
    assert m, "die README nennt die Testzahl nicht im Format „**N Tests**“"
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT, stdin=subprocess.DEVNULL).stdout
    zahl = int(re.search(r"(\d+) tests? collected", out).group(1))
    assert int(m.group(1)) == zahl
