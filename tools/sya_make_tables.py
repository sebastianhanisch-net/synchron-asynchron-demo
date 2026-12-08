"""Erzeugt die eingefrorenen Messtabellen `data/sya_tables.json` (alles, was live zu lange dauert oder als Befund in README und App steht).

Aufruf (Python des Test-venv, im Demo-Ordner):
    python tools/sya_make_tables.py                    # alle Blöcke außer 'alpha' neu rechnen und in die Datei schreiben
    python tools/sya_make_tables.py --block alpha      # nur den α-Übergang (rund eine Stunde, ein Kern)
    python tools/sya_make_tables.py --check            # schnelle Blöcke neu rechnen und mit der Datei vergleichen; α nur die ersten 12 Läufe zweier Zellen
    python tools/sya_make_tables.py --check --full     # alles neu rechnen und vergleichen (mit α eine Stunde)

Zufall: SplitMix64 (sya_rng.py), ein Strom je Lauf (sya_stream.py); die Zufalls-Seeds der Blöcke stehen unten und in der Datei.
Getrennte Aufgaben, getrennte Zufalls-Seeds: jeder Block hat seine eigenen Zufalls-Seeds, nichts wurde auf denselben Läufen abgestimmt und gemessen.

ENTSCHEIDUNGSKRITERIEN, VOR DEM LAUF FESTGELEGT (2026-12-08):
* „dicht“ = nicht eingefroren und Dichte > 0,10 (Dichte der Zellen); „eingefroren“ = Fixpunkt der synchronen Regel (geprüft alle 10 Schritte);
  „aktiv-dünn“ = weder noch.
* Der α-Übergang wird bei t = 16 000 aus dem Anteil dicht bestimmt. Plateau: Anteil dicht >= 0,95 und Anteil eingefroren <= 0,02.
  Der Übergang liegt zwischen dem größten α des Plateaus und dem kleinsten α mit Anteil dicht <= 0,05 (Spannweite auf dem Raster).
  Mitte = Stelle, an der der Anteil dicht (linear zwischen den Rasterpunkten) von >= 1/2 auf < 1/2 fällt.
* „stationär“ bei α heißt: der Anteil dicht ändert sich zwischen t = 8 000 und t = 16 000 um höchstens 0,10 (absolut).
* Eine **Schwellenzahl** wird nur genannt, wenn (a) alle Rasterpunkte der Spannweite stationär sind und (b) die Mitten bei N = 64 und N = 128 höchstens 0,02 auseinanderliegen.
  Sonst steht nur Spannweite und Mitte, ausdrücklich „bei N = … nicht stationär“.
* Goles: Ein Befund „Verletzung“ zählt nur bei Diagonale 0 oder +1 als Widerspruch zum Satz; Regel B und negative Diagonale sind Gegenproben.
* Dichteklassifikation: „löst die Aufgabe“ = alle 2^N Zustände; streng = Zustand zur Zeit 2N gleich Ziel und bleibt bis 3N; großzügig = Ziel irgendwann bis 2N durchlaufen.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import sya_constants as C  # noqa: E402
import sya_density as D  # noqa: E402
import sya_goles as G  # noqa: E402
import sya_life as L  # noqa: E402
import sya_torus as T  # noqa: E402
from sya_stream import Streams, run_seeds  # noqa: E402

OUT = ROOT / "data" / "sya_tables.json"
SEEDS = {"alpha": 710000, "goles": 910000, "goles_diag": 920000, "density_sample": 930000, "density_noise": 940000, "glider": 950000}
QUICK = ("goles", "enum3", "torus_small", "density")
ALL_BLOCKS = ("goles", "enum3", "enum4", "torus_small", "torus_45", "density", "glider", "alpha")


# ------------------------------------------------------------------------------------------------ Blöcke
def block_goles() -> dict:
    nets = {10: 2000, 20: 1000, 50: 300}
    cases = [(10, d, diag) for d in (0.2, 0.5, 0.9) for diag in ("zero", "nonneg", "neg")] + [(20, 0.5, "zero"), (20, 0.5, "nonneg"), (50, 0.5, "zero"), (50, 0.5, "nonneg")]
    rows = []
    for ci, (n, dens, diag) in enumerate(cases):
        for ri, rule in enumerate(("A", "B")):
            seeds = run_seeds(SEEDS["goles"] + 10 * ci + ri, nets[n])
            rnd = G.evaluate(n, dens, diag, rule, "random", nets[n], seeds)
            fix = G.evaluate(n, dens, diag, rule, "fixed", nets[n], seeds)
            assert (rnd["p1"], rnd["p2"], rnd["longer"]) == (fix["p1"], fix["p2"], fix["longer"])  # parallel hängt nicht von der Reihenfolge ab
            rows.append({"n": n, "dens": dens, "diag": diag, "rule": rule, "nets": nets[n], "p1": rnd["p1"], "p2": rnd["p2"], "longer": rnd["longer"],
                         "random_fixed": rnd["fixed"], "random_increased": rnd["increased"], "fixed_fixed": fix["fixed"], "fixed_increased": fix["increased"],
                         "max_sweeps": rnd["max_sweeps"]})
    diag_rows = []
    for di, dens in enumerate((0.2, 0.5, 0.9)):
        for gi, diag in enumerate(("neg", "allneg")):
            for ri, rule in enumerate(("A", "B")):
                seeds = run_seeds(SEEDS["goles_diag"] + 100 * di + 10 * gi + ri, 2000)
                rnd = G.evaluate(10, dens, diag, rule, "random", 2000, seeds)
                fix = G.evaluate(10, dens, diag, rule, "fixed", 2000, seeds)
                diag_rows.append({"n": 10, "dens": dens, "diag": diag, "rule": rule, "nets": 2000, "p1": rnd["p1"], "p2": rnd["p2"], "longer": rnd["longer"],
                                  "random_fixed": rnd["fixed"], "random_increased": rnd["increased"], "fixed_fixed": fix["fixed"], "fixed_increased": fix["increased"]})
    return {"rows": rows, "diag_rows": diag_rows}


def _enum_counts(w, th, rule, orders):
    nonneg = (np.einsum("kii->ki", w) >= 0).all(axis=1)
    fixed_all = np.ones(len(w), dtype=bool)
    first = None
    for od in orders:
        pm, fx = G.all_states_check(w, th, rule, od)
        fixed_all &= fx
        if first is None:
            first = (pm, fx)
    pm0, fx0 = first
    return {"max_parallel_period": int(pm0.max()), "parallel_longer_than_2": int((pm0 > 2).sum()), "nets": int(len(w)),
            "seq_nonfixed_nonneg_diag": int((~fixed_all & nonneg).sum()), "seq_nonfixed_neg_diag": int((~fixed_all & ~nonneg).sum()),
            "seq_nonfixed_first_order": int((~fx0).sum()), "nonneg_nets": int(nonneg.sum())}


def block_enum3() -> dict:
    import itertools

    orders = list(itertools.permutations(range(3)))
    out = {}
    w3, t3 = G.enumerate_nets(3, (-1, 0, 1))
    wm, tm = G.enumerate_nets(3, (-1,))
    wz, tz = G.enumerate_nets(3, (-1, 0))
    for rule in ("A", "B"):
        out[f"n3_all_{rule}"] = _enum_counts(w3, t3, rule, orders)
        out[f"n3_allneg_{rule}"] = _enum_counts(wm, tm, rule, orders)
        out[f"n3_negzero_{rule}"] = _enum_counts(wz, tz, rule, orders)
    return out


def block_enum4() -> dict:
    w4, t4 = G.enumerate_nets(4, (0,))
    out = {}
    for rule in ("A", "B"):
        pm, fa = G.all_states_check(w4, t4, rule, (0, 1, 2, 3))
        _, fb = G.all_states_check(w4, t4, rule, (3, 2, 1, 0))
        out[f"n4_zero_{rule}"] = {"nets": int(len(w4)), "max_parallel_period": int(pm.max()), "parallel_longer_than_2": int((pm > 2).sum()),
                                  "seq_nonfixed_0123": int((~fa).sum()), "seq_nonfixed_3210": int((~fb).sum())}
    return out


def _torus_entry(h: int, w: int) -> dict:
    return {
        "life_periods": {str(k): v for k, v in T.periods(h, w, "life").items()},
        "majority_periods": {str(k): v for k, v in T.periods(h, w, "majority").items()},
        "life_fixed_order_fixpoints": T.fixed_order_fixpoints(h, w, "life"),
        "majority_fixed_order_fixpoints": T.fixed_order_fixpoints(h, w, "majority"),
        "states": 1 << (h * w),
    }


def block_torus_small() -> dict:
    return {"3x5": _torus_entry(3, 5), "4x4": _torus_entry(4, 4)}


def block_torus_45() -> dict:
    return {"4x5": _torus_entry(4, 5)}


def block_density() -> dict:
    exact = {}
    for n in C.D_N_OPTIONS:
        tab = D.pair_table(n)
        h = (n - 1) // 2
        exact[str(n)] = {"table": {str(k): v for k, v in tab.items()}, "smallest": list(D.smallest_pair(tab)), "hand_pair_correct": D.pair_correct(n, h, h + 1),
                         "states": 1 << n}
    single = {}
    for n in (7, 9, 11, 13, 15):
        r = D.single_rules(n)
        single[str(n)] = {"states": r["states"], "generous_solving": r["generous_solving"], "strict_solving": r["strict_solving"], "generous": r["generous"],
                          "strict": r["strict"], "generous_counts": r["generous_counts"], "strict_counts": r["strict_counts"]}
    sample = {}
    runs = 10000
    for ni, n in enumerate(C.D_NS_OPTIONS):
        row = {}
        for ki, kind in enumerate(("bernoulli", "knapp")):
            ok = D.classify_sample(Streams(run_seeds(SEEDS["density_sample"] + 10 * ni + ki, runs)), n, kind, "pair", 0.0)
            row[f"pair_{kind}"] = round(ok * runs)
        gk = D.classify_sample(Streams(run_seeds(SEEDS["density_sample"] + 10 * ni + 5, runs)), n, "bernoulli", "gkl", 0.0)
        row["gkl_bernoulli"] = round(gk * runs)
        row["runs"] = runs
        sample[str(n)] = row
    noise = []
    for ei, eps in enumerate((0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2)):
        ok = D.classify_sample(Streams(run_seeds(SEEDS["density_noise"] + ei, runs)), 51, "knapp", "pair", eps, 25, 26)
        noise.append({"eps": eps, "success": round(ok * runs), "runs": runs})
    return {"exact": exact, "single": single, "sample": sample, "noise": noise}


def block_glider() -> dict:
    out = {"n": 64, "runs": 500, "steps": 100, "alpha": [], "noise": []}
    for ai, alpha in enumerate((1.0, 0.999, 0.99, 0.95, 0.9)):
        times, shares = L.glider_survival(64, run_seeds(SEEDS["glider"] + ai, 500), 100, alpha, 0.0)
        out["alpha"].append({"alpha": alpha, "times": times, "with_glider": [round(s * 500) for s in shares]})
    for ei, eps in enumerate((0.0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3)):
        times, shares = L.glider_survival(64, run_seeds(SEEDS["glider"] + 100 + ei, 500), 100, 1.0, eps)
        out["noise"].append({"eps": eps, "times": times, "with_glider": [round(s * 500) for s in shares]})
    return out


def alpha_cell(n: int, ai: int, runs: int | None = None) -> dict:
    alpha = C.TABLE_ALPHAS[ai]
    total = C.TABLE_RUNS[n]
    seed = SEEDS["alpha"] + 10 * n + ai
    seeds = run_seeds(seed, total)[: (runs or total)]
    res = L.simulate("alpha", n, seeds, C.TABLE_STEPS, C.DEFAULT_P, alpha, checks=C.TABLE_CHECKS, check_every=C.CHECK_EVERY)
    return {"alpha": alpha, "master_seed": seed, "runs": len(seeds), "frozen_t": res.frozen_t.tolist(),
            "live_at": {str(c): np.rint(res.dens_at[c] * n * n).astype(int).tolist() for c in C.TABLE_CHECKS}}


def block_alpha(store=None) -> dict:
    out = {}
    for n in C.TABLE_N:
        cells = {}
        for ai, alpha in enumerate(C.TABLE_ALPHAS):
            t0 = time.time()
            cells[f"{alpha:.2f}"] = alpha_cell(n, ai)
            print(f"  alpha N={n} α={alpha:.2f}: {time.time() - t0:.0f} s", flush=True)
            if store:
                store({"N": n, "cells": dict(cells), "done": out})
        out[str(n)] = {"runs": C.TABLE_RUNS[n], "p": C.DEFAULT_P, "steps": C.TABLE_STEPS, "checks": list(C.TABLE_CHECKS), "cells": cells}
    return out


BLOCK_FUNCS = {"goles": block_goles, "enum3": block_enum3, "enum4": block_enum4, "torus_small": block_torus_small, "torus_45": block_torus_45,
               "density": block_density, "glider": block_glider, "alpha": block_alpha}


# ------------------------------------------------------------------------------------------------ Datei
def load() -> dict:
    if OUT.is_file():
        return json.loads(OUT.read_text(encoding="utf-8"))
    return {}


def save(data: dict) -> None:
    OUT.parent.mkdir(exist_ok=True)
    data["meta"] = {"erzeugt_von": "tools/sya_make_tables.py", "zufall": "SplitMix64 (sya_rng.py), ein Strom je Lauf (sya_stream.py)", "seeds": SEEDS}
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        f.write("\n")
    tmp.replace(OUT)


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True))


def run(blocks):
    data = load()
    for name in blocks:
        t0 = time.time()
        print(f"Block {name} ...", flush=True)
        if name == "alpha":
            def store(partial):
                cur = dict(data.get("alpha", {}))
                for n, v in partial["done"].items():
                    cur[n] = v
                n = partial["N"]
                cur[str(n)] = {"runs": C.TABLE_RUNS[n], "p": C.DEFAULT_P, "steps": C.TABLE_STEPS, "checks": list(C.TABLE_CHECKS), "cells": partial["cells"]}
                data["alpha"] = cur
                save(data)
            data["alpha"] = _norm(block_alpha(store))
        else:
            data[name] = _norm(BLOCK_FUNCS[name]())
        save(data)
        print(f"Block {name}: {time.time() - t0:.0f} s", flush=True)


def check(full: bool) -> int:
    data = load()
    fehler = 0
    blocks = ALL_BLOCKS if full else QUICK
    for name in blocks:
        t0 = time.time()
        if name == "alpha":
            continue
        neu = _norm(BLOCK_FUNCS[name]())
        gleich = neu == data.get(name)
        fehler += not gleich
        print(f"{name}: {'gleich' if gleich else 'ABWEICHUNG'} ({time.time() - t0:.0f} s)", flush=True)
    stored = data.get("alpha", {})
    if full:
        t0 = time.time()
        neu = _norm(block_alpha())
        gleich = neu == stored
        fehler += not gleich
        print(f"alpha (vollständig): {'gleich' if gleich else 'ABWEICHUNG'} ({time.time() - t0:.0f} s)", flush=True)
    else:
        for n, ai in ((64, 5), (64, 6), (128, 6)):
            alpha = C.TABLE_ALPHAS[ai]
            cell = _norm(alpha_cell(n, ai, runs=12))
            alt = stored[str(n)]["cells"][f"{alpha:.2f}"]
            ref = {"alpha": alt["alpha"], "master_seed": alt["master_seed"], "runs": 12, "frozen_t": alt["frozen_t"][:12],
                   "live_at": {c: v[:12] for c, v in alt["live_at"].items()}}
            gleich = cell == _norm(ref)
            fehler += not gleich
            print(f"alpha N={n} α={alpha:.2f} (erste 12 Läufe): {'gleich' if gleich else 'ABWEICHUNG'}", flush=True)
    print(f"GESAMT: {len(blocks)} Blöcke, {fehler} Abweichungen")
    return 1 if fehler else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--block", choices=ALL_BLOCKS, action="append")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check(a.full))
    run(a.block or [b for b in ALL_BLOCKS if b != "alpha"])


if __name__ == "__main__":
    main()
