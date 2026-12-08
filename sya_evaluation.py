"""Auswertung: Rechenbudget, Anteile und Übergang aus den Tabellen, Verdikte als reine Funktionen `(Art, Text)`.

Jedes Verdikt bekommt Zahlen, keine Zufalls-Seeds; Art ist der Name einer Streamlit-Funktion ('success', 'info', 'warning').
Alle Texte nennen Bedingungen (Größe, Startdichte, Zahl der Läufe) im selben Satz wie die Zahl."""

import math

import sya_constants as C


def de(x: float, digits: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{digits}f}".replace(".", ",")


def gde(x: float) -> str:
    """Zahl im kürzesten Format mit Dezimalkomma (0,0001; sehr kleine Werte bleiben in der Form 1e-05)."""
    return f"{x:g}".replace(".", ",")


def pct(x: float, digits: int = 0) -> str:
    return de(100 * x, digits) + " %"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def binom_se(p: float, n: int) -> float:
    """Standardfehler eines Anteils p aus n unabhängigen Läufen (Binomial)."""
    return math.sqrt(max(p * (1 - p), 0.0) / n) if n > 0 else float("nan")


# ------------------------------------------------------------------------------------------------ Rechenbudget
def budget_steps(scheme: str, runs: int, n: int, steps: int) -> tuple[int, bool]:
    """Wie viele Schritte (bzw. Durchläufe) die App höchstens rechnet: (Schritte, wurde gekürzt?).
    synchron und alpha: runs * steps * n^2 <= BUDGET_CELL_STEPS; zufällig sequentiell: runs * Durchläufe * n^2 <= BUDGET_SEQ_UPDATES."""
    limit = C.BUDGET_SEQ_UPDATES if scheme in ("zufaellig", "fest") else C.BUDGET_CELL_STEPS
    allowed = max(1, limit // (runs * n * n))
    used = min(steps, allowed)
    return used, used < steps


# ------------------------------------------------------------------------------------------------ Anteile aus der α-Tabelle
def cell_shares(cell: dict, n: int, t: int, dense_above: float = C.DENSE_ABOVE) -> dict:
    """Anteile (in Läufen) zur Prüfzeit t aus einer Tabellenzelle: dicht, eingefroren, aktiv-dünn, dazu die Zahlen."""
    runs = cell["runs"]
    ft = cell["frozen_t"]
    live = cell["live_at"][str(t)]
    frozen = sum(1 for x in ft if 0 <= x <= t)
    dense = sum(1 for x, lv in zip(ft, live) if not (0 <= x <= t) and lv / (n * n) > dense_above)
    sparse = runs - frozen - dense
    return {"runs": runs, "dense_n": dense, "frozen_n": frozen, "sparse_n": sparse, "dicht": dense / runs, "eingefroren": frozen / runs, "aktiv_duenn": sparse / runs}


def alpha_curve(table: dict, n: int, t: int, dense_above: float = C.DENSE_ABOVE) -> list[dict]:
    """Die Zeilen der Tabelle für die Größe n zur Prüfzeit t, aufsteigend nach α (Dichteschwelle für „dicht“: Standard 0,10)."""
    cells = table["alpha"][str(n)]["cells"]
    rows = []
    for key in sorted(cells, key=float):
        s = cell_shares(cells[key], n, t, dense_above)
        s["alpha"] = float(key)
        rows.append(s)
    return rows


def middle(points: list[tuple[float, float]]) -> float | None:
    """Stelle (linear zwischen den Rasterpunkten), an der der Anteil von >= 1/2 auf < 1/2 fällt; None, wenn das nicht im Raster geschieht."""
    for (a0, y0), (a1, y1) in zip(points, points[1:]):
        if y0 >= 0.5 > y1:
            return a0 + (a1 - a0) * (y0 - 0.5) / (y0 - y1)
    return None


def stationarity(table: dict, n: int) -> list[dict]:
    """Je α: Anteil dicht und eingefroren bei t = 8 000 und 16 000, Änderung des Anteils dicht, stationär (|Änderung| <= 0,10)?"""
    a8 = {r["alpha"]: r for r in alpha_curve(table, n, 8000)}
    out = []
    for r in alpha_curve(table, n, 16000):
        p = a8[r["alpha"]]
        d = r["dicht"] - p["dicht"]
        out.append({"alpha": r["alpha"], "dense8": p["dicht"], "dense16": r["dicht"], "frozen8": p["eingefroren"], "frozen16": r["eingefroren"], "delta": d,
                    "stationary": abs(d) <= C.STATIONARY_TOL + 1e-9, "runs": r["runs"]})
    return out


def transition_span(curve: list[dict]) -> tuple[float | None, float | None]:
    """(größtes α des Plateaus, kleinstes α mit Anteil dicht <= 0,05): Plateau = Anteil dicht >= 0,95 und Anteil eingefroren <= 0,02 (vorab festgelegt)."""
    plateau = [r["alpha"] for r in curve if r["dicht"] >= 0.95 and r["eingefroren"] <= 0.02]
    # das Plateau reicht von unten bis zum ersten Rasterpunkt, der es verlässt
    top = None
    for r in curve:
        if r["dicht"] >= 0.95 and r["eingefroren"] <= 0.02:
            top = r["alpha"]
        else:
            break
    low = [r["alpha"] for r in curve if r["dicht"] <= 0.05]
    return (top if plateau else None), (min(low) if low else None)


# ------------------------------------------------------------------------------------------------ Verdikte
def verdict_clock(scheme: str, alpha: float, n: int, p: float, runs: int, frozen: int, steps_done: int, steps_requested: int) -> tuple[str, str]:
    """Experiment 1: wie viele Läufe sind nach der gerechneten Zeit eingefroren (Fixpunkt der synchronen Regel)?"""
    kopf = f"Torus {n} × {n}, Startdichte {de(p)}, {runs} Läufe"
    if scheme == "zufaellig":
        zeit = f"{thousands(steps_done)} Durchläufen (je {thousands(n * n)} Einzelaktualisierungen)"
        text = f"Zufällig sequentiell: nach {zeit} sind {frozen} von {runs} Läufen eingefroren ({kopf})."
    elif scheme == "synchron" or alpha >= 1.0:
        text = (f"Synchron (α = 1): nach {thousands(steps_done)} Schritten sind {frozen} von {runs} Läufen eingefroren ({kopf}); "
                f"in den übrigen {runs - frozen} läuft die Dynamik weiter (Oszillatoren oder noch Einschwingen, nicht unterschieden).")
    else:
        text = f"Bei α = {de(alpha)} sind nach {thousands(steps_done)} Schritten {frozen} von {runs} Läufen eingefroren ({kopf})."
    if steps_done < steps_requested:
        unit = "Durchläufe" if scheme == "zufaellig" else "Schritte"
        text += f" Das Rechenbudget hat die {unit} von {thousands(steps_requested)} auf {thousands(steps_done)} gekürzt."
        return "warning", text
    return "info", text


def verdict_transition(table: dict, n: int, t: int) -> tuple[str, str]:
    """Experiment 2: Mitte des Übergangs bei Prüfzeit t und die Stellen, die das Stationaritäts-Kriterium (t = 8 000 gegen 16 000) verletzen."""
    curve = alpha_curve(table, n, t)
    runs = curve[0]["runs"]
    mid = middle([(r["alpha"], r["dicht"]) for r in curve])
    a_lo, a_hi = curve[0]["alpha"], curve[-1]["alpha"]
    if mid is None:
        mtext = f"Der Anteil dicht fällt bei Prüfzeit {thousands(t)} Schritten im Raster {de(a_lo)} bis {de(a_hi)} nicht unter ½ (N = {n}, {runs} Läufe)."
    else:
        mtext = f"Mitte bei α ≈ {de(mid, 3)} (Anteil dicht = ½ bei Dichteschwelle {de(C.DENSE_ABOVE)}, linear zwischen den Rasterpunkten; N = {n}, {runs} Läufe, Prüfzeit {thousands(t)} Schritte; die Lage hängt an dieser Schwelle)."
    schlecht = [s for s in stationarity(table, n) if not s["stationary"]]
    if schlecht:
        teile = [f"bei α = {de(s['alpha'])} noch nicht stationär (Anteil dicht {de(s['dense8'])} → {de(s['dense16'])}, eingefroren {de(s['frozen8'])} → {de(s['frozen16'])} "
                 f"zwischen t = 8 000 und 16 000)" for s in schlecht]
        stext = "; ".join(teile) + "."
    else:
        stext = "Kein Rasterpunkt verletzt das Kriterium der Stationarität (Änderung des Anteils dicht zwischen t = 8 000 und 16 000 höchstens 0,10)."
    return "info", f"{mtext} {stext}"


def verdict_goles(row: dict, diag: str) -> tuple[str, str]:
    """Experiment 3: Zahlen einer Zeile (evaluate) und ob sie zum Satz passen. diag: 'zero', 'nonneg', 'neg', 'allneg'; row['order']: 'random' oder 'fixed'."""
    nets = row["nets"]
    ordertext = "zufällige Reihenfolge" if row["order"] == "random" else "feste Reihenfolge"
    text = (f"{row['p1']} von {nets} Netzen: parallel Fixpunkt, {row['p2']} Zweierzyklus, {row['longer']} mit längerer Periode "
            f"(oder in 8 Schritten nicht zurückgekehrt) [n = {row['n']}, Kantendichte {de(row['dens'], 1)}, Regel {row['rule']}]. "
            f"Sequentiell ({ordertext}, bis {row['max_sweeps']} Durchläufe): Fixpunkt in {row['fixed']} von {nets} Netzen; Energie bei mindestens einer Einzelaktualisierung "
            f"gestiegen in {row['increased']}.")
    nonneg = diag in ("zero", "nonneg")
    if row["longer"] > 0:
        return "warning", text + f" Parallel gibt es {row['longer']} Netze mit Periode über 2 (oder zu kurze Einlaufzeit): das widerspricht dem Satz."
    if nonneg and (row["fixed"] < nets or row["increased"] > 0):
        return "warning", text + " Bei nichtnegativer Diagonale sollte sequentiell jedes Netz einen Fixpunkt erreichen und die Energie nie steigen: Das widerspricht dem Satz."
    if nonneg:
        return "success", text + " Das stimmt mit dem Satz überein (nichtnegative Diagonale: sequentiell Fixpunkt, Energie steigt nie)."
    if row["fixed"] < nets:
        return "info", text + f" Gegenfall: Bei negativer Diagonale erreichen {nets - row['fixed']} Netze sequentiell keinen Fixpunkt; die Zusage des Satzes gilt hier nicht."
    return "info", text + " Bei negativer Diagonale gilt die Zusage des Satzes nicht; in diesen Netzen und dieser Regel gab es dennoch keinen Gegenfall."


def verdict_glider(alpha: float, eps: float, t: int, with_glider: int, runs: int, n: int) -> tuple[str, str]:
    """Experiment 4: Anteil der Läufe mit Gleiter zur Zeit t neben der Untergrenze α^(4t) (nur ohne Rauschen gerechnet)."""
    approx = glider_approx(alpha, t)
    share = with_glider / runs
    text = (f"Nach {t} Schritten haben {with_glider} von {runs} Läufen noch einen Gleiter ({pct(share, 1)}; ein Gleiter im leeren Torus {n} × {n}, α = {de(alpha, 3)}, "
            f"ε = {gde(eps)}). Untergrenze α^(4t) = {pct(approx, 1)} (nur für ε = 0 gerechnet).")
    if alpha >= 1.0 and eps <= 0.0:
        return "info", text + " Kein Effekt: synchron und ohne Rauschen läuft der Gleiter ungestört."
    return "info", text


def glider_approx(alpha: float, t: int) -> float:
    """Untergrenze: ein Gleiter ändert je Schritt 4 Zellen; ein α-Schritt liefert das synchrone Ergebnis, wenn alle 4 aktualisiert werden (Wahrscheinlichkeit α^4);
    α^(4t) ist die Wahrscheinlichkeit, dass die synchrone Bahn unbeschädigt bleibt."""
    return alpha ** (4 * t)


def verdict_pair(n: int, t1: int, t2: int, correct: int, smallest: tuple[int, int] | None) -> tuple[str, str]:
    """Experiment 5, exakte Aufzählung: richtig klassifizierte Zustände des Paares (t1, t2) und das kleinste gemessene Paar."""
    total = 1 << n
    sm = (f"kleinstes gemessenes Paar (kleinstes t1, dann kleinstes t2; Suchfenster t1 ≤ N, t2 ≤ N + 1): ({smallest[0]}, {smallest[1]})" if smallest
          else "kein Paar im Suchfenster (t1 ≤ N, t2 ≤ N + 1) klassifiziert alle Zustände")
    text = f"Mit ({t1}, {t2}) werden {thousands(correct)} von {thousands(total)} Zuständen richtig klassifiziert (N = {n}, Ring, alle Zustände aufgezählt); {sm}."
    return ("success" if correct == total else "info"), text


def verdict_single_rules(n: int, rec: dict | None) -> tuple[str, str]:
    """Experiment 5: von den 256 elementaren Regeln lösen streng bzw. großzügig die Aufgabe (rec aus single_rules oder der Tabelle; None = nicht gemessen)."""
    if rec is None:
        return "info", f"Für N = {n} sind die 256 Regeln einzeln nicht gemessen."
    total = rec["states"]
    gs, ss = rec["generous_solving"], rec["strict_solving"]
    gl = ", ".join(str(r) for r in gs) if gs else "keine"
    text = (f"N = {n} (alle {thousands(total)} Zustände): von den 256 elementaren Regeln lösen streng {len(ss)} die Aufgabe (bestes Ergebnis {thousands(rec['strict']['best'])} von "
            f"{thousands(total)}), großzügig {len(gs)} ({gl}; bestes Ergebnis {thousands(rec['generous']['best'])} von {thousands(total)}). "
            f"Streng: der Zustand zur Zeit 2N ist das Ziel und bleibt es bis 3N; großzügig: das Ziel wird irgendwann bis 2N durchlaufen.")
    return "info", text


def verdict_sample(n: int, runs: int, kind: str, eps: float, pair_ok: int, gkl_ok: int) -> tuple[str, str]:
    """Experiment 5, Stichprobe: Erfolgsanteil des Paares ((N−1)/2, (N+1)/2) und der GKL-Regel (2N Schritte), beide mit demselben Rauschen."""
    pp, pg = pair_ok / runs, gkl_ok / runs
    startkind = "jede Zelle mit Wahrscheinlichkeit ½" if kind == "bernoulli" else "genau (N + 1) / 2 oder (N − 1) / 2 Einsen"
    text = (f"N = {n}, {thousands(runs)} Starts ({startkind}), ε = {gde(eps)}: Paar ({(n - 1) // 2}, {(n + 1) // 2}) richtig in {pct(pp, 1)} der Läufe "
            f"(Standardfehler {pct(binom_se(pp, runs), 1)}), GKL (Radius 3, {2 * n} Schritte) in {pct(pg, 1)} (Standardfehler {pct(binom_se(pg, runs), 1)}).")
    return "info", text
