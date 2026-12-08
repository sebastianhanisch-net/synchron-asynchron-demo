"""Texte der App und Kennzahlen, die in App und README stehen: alle Zahlen kommen aus den eingefrorenen Tabellen (data/sya_tables.json) oder aus der Rechnung,
nie von Hand. `tests/test_claims.py` rechnet jede Kennzahl nach und prüft, dass die README sie nennt."""

import sya_constants as C
from sya_density import zell_alpha_count
from sya_evaluation import alpha_curve, binom_se, de, gde, middle, pct, stationarity, thousands, transition_span

MODELL_HINWEIS = ("Modell mit erfundenen Zufallsdaten (Zufalls-Seed in der Seitenleiste): keine Aussage über reale Systeme, keine Beratung. "
                  "Alle Zahlen gelten für die genannten Größen, Startdichten und Läufe.")

INTRO = """
Viele **Zellularautomaten** (cellular automata, CA) lassen alle Zellen im selben Takt umschalten, **synchron**. Diese Demo ändert den **Takt** und misst, was daran hängt: bei
Conways **Spiel des Lebens** („Life“) auf dem Torus, bei **symmetrischen Schwellennetzen** (Satz von Goles) und bei der **Dichteklassifikation** auf einem Ring.
Experimente 1 und 2 zeigen, wie Life je nach Takt **einfriert** oder dicht bleibt, Experiment 3 prüft den Satz von Goles durch Nachzählen, Experiment 4 zeigt, was **Takt und
Rauschen** einem einzelnen **Gleiter** (glider) antun, Experiment 5 vergleicht Aktualisierungsregeln für die Dichteaufgabe.

Weiter unten: die Abschnitte **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""

HOW = """
1. **Life** (Regel B3/S23): Eine tote Zelle wird lebendig, wenn **genau 3** der 8 Nachbarn (Moore-Nachbarschaft) leben; eine lebende Zelle bleibt, wenn **2 oder 3** Nachbarn leben, sonst stirbt sie.
   Das Gitter ist ein **Torus** (die Ränder sind verbunden), der Start ist zufällig mit Dichte *p* (Standard 0,3).
2. **Vier Takte (update schemes):** *synchron*: alle Zellen gleichzeitig, aus den alten Werten. *α-asynchron* (α-asynchronous updating): je Schritt aktualisiert jede Zelle unabhängig mit Wahrscheinlichkeit α,
   die Nachbarn zählen mit ihren alten Werten; α = 1 ist synchron. *Zufällig sequentiell* (random sequential): je Durchlauf wird jede Zelle einmal in zufälliger Reihenfolge aktualisiert, jede Änderung wirkt sofort.
   *Fest sequentiell*: dasselbe in Zeilenreihenfolge. **Rauschen ε**: nach jedem Schritt kippt jede Zelle mit Wahrscheinlichkeit ε.
3. **Eingefroren** heißt: das Gitter ist ein **Fixpunkt der synchronen Regel**; er bleibt unter jedem Takt stehen (absorbierend). **Dicht** heißt: nicht eingefroren und Dichte über 0,10. Weder noch heißt **aktiv, dünn**.
4. **Satz von Goles** (aus der Literatur, nur Suchtreffer gelesen, Original nicht): bei einem **symmetrischen Schwellennetz** endet der parallele Lauf in einem Fixpunkt oder Zweierzyklus; der sequentielle bei nichtnegativer Diagonale in einem Fixpunkt.
   Die App zählt das nach (Experiment 3), sie setzt es nicht voraus. **Regel A:** neu 1 bei Feld ≥ 0. **Regel B:** neu 1 bei Feld > 0, 0 bei Feld < 0, bei 0 bleibt der Zustand.
5. **Dichteklassifikation** (density classification) auf dem Ring: alles 1, wenn mehr als die Hälfte der Zellen 1 ist, sonst alles 0. **Regel 184** (Verkehrsregel) erhält die Zahl der Einsen, **Regel 232** ist die Mehrheit aus drei Zellen;
   **GKL** (Radius 3) ist eine bekannte Regel für diese Aufgabe, hier nur mit eigenen Messungen verwendet.
6. **Warum das zählt:** Der synchrone Takt ist ein **Sonderfall**. Die Messzahlen dieser Seite nennen ihre Bedingungen (Takt, Gittergröße, Startdichte, Zahl der Läufe), weil sie sonst nicht gelten.
"""

MITTE_SCHWELLEN = (0.04, C.DENSE_ABOVE, 0.16)  # Dichteschwellen, bei denen die Lage der Mitte gegengerechnet wird (die Mitte hängt an der Schwelle für „dicht“)


def _gz(n: int) -> str:
    return thousands(n)


def goles_facts(t: dict) -> dict:
    """Kennzahlen zu Experiment 3 aus den Tabellen: Zeilen, Gegenproben, Aufzählungen und die kleinen Tori."""
    g = t["goles"]
    rows = g["rows"]
    nonneg = [r for r in rows if r["diag"] in ("zero", "nonneg")]
    f = {
        "g_rows": len(rows),
        "g_rows_parallel_ok": sum(1 for r in rows if r["longer"] == 0),
        "g_nonneg_rows": len(nonneg),
        "g_nonneg_ok": sum(1 for r in nonneg if r["random_fixed"] == r["nets"] and r["fixed_fixed"] == r["nets"] and r["random_increased"] == 0 and r["fixed_increased"] == 0),
        "g_nets_min": min(r["nets"] for r in rows),
        "g_nets_max": max(r["nets"] for r in rows),
    }
    dr = {(r["dens"], r["diag"], r["rule"]): r for r in g["diag_rows"]}
    for diag in ("neg", "allneg"):
        f[f"g_{diag}_A_fixed"] = [dr[(d, diag, "A")]["fixed_fixed"] for d in (0.2, 0.5, 0.9)]
        f[f"g_{diag}_A_random"] = [dr[(d, diag, "A")]["random_fixed"] for d in (0.2, 0.5, 0.9)]
        f[f"g_{diag}_B_all"] = all(dr[(d, diag, "B")]["fixed_fixed"] == 2000 and dr[(d, diag, "B")]["random_fixed"] == 2000 for d in (0.2, 0.5, 0.9))
        f[f"g_{diag}_parallel_longer"] = sum(dr[(d, diag, r)]["longer"] for d in (0.2, 0.5, 0.9) for r in ("A", "B"))
    e3 = t["enum3"]
    f["e3_nets"] = e3["n3_all_A"]["nets"]
    f["e3_period"] = e3["n3_all_A"]["max_parallel_period"]
    f["e3_nonneg_nets"] = e3["n3_all_A"]["nonneg_nets"]
    f["e3_A_nonneg_bad"] = e3["n3_all_A"]["seq_nonfixed_nonneg_diag"]
    f["e3_A_neg_bad"] = e3["n3_all_A"]["seq_nonfixed_neg_diag"]
    f["e3_B_bad"] = e3["n3_all_B"]["seq_nonfixed_nonneg_diag"] + e3["n3_all_B"]["seq_nonfixed_neg_diag"]
    f["e3_allneg_nets"] = e3["n3_allneg_A"]["nets"]
    f["e3_allneg_bad"] = e3["n3_allneg_A"]["seq_nonfixed_neg_diag"]
    f["e4_nets"] = t["enum4"]["n4_zero_A"]["nets"]
    f["e4_bad"] = sum(t["enum4"][k][c] for k in t["enum4"] for c in ("seq_nonfixed_0123", "seq_nonfixed_3210"))
    f["e4_period"] = max(t["enum4"][k]["max_parallel_period"] for k in t["enum4"])
    for key in ("3x5", "4x4", "4x5"):
        tor = t["torus_small"].get(key) or t["torus_45"][key]
        f[f"torus_{key}"] = tor
    return f


def glider_facts(t: dict) -> dict:
    gl = t["glider"]
    out = {"gl_n": gl["n"], "gl_runs": gl["runs"], "gl_steps": gl["steps"]}
    for row in gl["alpha"]:
        out[f"gl_alpha_{row['alpha']}"] = row["with_glider"][-1]
    for row in gl["noise"]:
        out[f"gl_eps_{row['eps']}"] = row["with_glider"][-1]
    return out


def density_facts(t: dict) -> dict:
    d = t["density"]
    f = {}
    ns = sorted(int(n) for n in d["exact"])
    f["d_sizes"] = ns
    f["d_smallest"] = {n: tuple(d["exact"][str(n)]["smallest"]) for n in ns}
    f["d_hand_all"] = all(d["exact"][str(n)]["hand_pair_correct"] == d["exact"][str(n)]["states"] for n in ns)
    f["d_smallest_formula"] = all(f["d_smallest"][n] == ((n - 3) // 2, (n - 1) // 2) for n in ns)
    f["d_strict_none"] = {n: not d["single"][str(n)]["strict_solving"] for n in (7, 9, 11, 13, 15)}
    f["d_generous_solving"] = {n: d["single"][str(n)]["generous_solving"] for n in (7, 9, 11, 13, 15)}
    f["d_strict_best7"] = d["single"]["7"]["strict"]["best"]
    f["d_generous_best15"] = d["single"]["15"]["generous"]["best"]
    f["d_sample"] = d["sample"]
    f["d_noise"] = d["noise"]
    return f


def alpha_facts(t: dict) -> dict:
    """Kennzahlen des α-Übergangs: je Größe Plateau, Spannweite, Mitte (Prüfzeit 16 000), Stationarität, Anteile bei α = 0,90 und 0,92."""
    out = {"alpha_ns": list(C.TABLE_N), "alpha_runs": {n: C.TABLE_RUNS[n] for n in C.TABLE_N}}
    for n in C.TABLE_N:
        curve = alpha_curve(t, n, 16000)
        top, low = transition_span(curve)
        out[f"mid_{n}"] = middle([(r["alpha"], r["dicht"]) for r in curve])
        mids = [middle([(r["alpha"], r["dicht"]) for r in alpha_curve(t, n, 16000, thr)]) for thr in MITTE_SCHWELLEN]
        out[f"mid_range_{n}"] = (min(mids), max(mids)) if None not in mids else None
        out[f"plateau_top_{n}"] = top
        out[f"low_{n}"] = low
        out[f"curve_{n}"] = {r["alpha"]: r for r in curve}
        out[f"stat_{n}"] = stationarity(t, n)
    return out


def threshold_named(t: dict) -> bool:
    """Vorab festgelegte Bedingung (Kopf von tools/sya_make_tables.py): eine Schwellenzahl wird nur genannt, wenn alle Rasterpunkte stationär sind und die Mitten bei N = 64 und 128
    höchstens 0,02 auseinanderliegen."""
    af = alpha_facts(t)
    stationary = all(s["stationary"] for n in C.TABLE_N for s in af[f"stat_{n}"])
    mids = [af[f"mid_{n}"] for n in C.TABLE_N]
    return stationary and None not in mids and abs(mids[0] - mids[1]) <= 0.02 + 1e-9


def verdict_core(t: dict) -> tuple[str, str]:
    """Kernfrage: Zahlen aus den Tabellen, Bedingungen im selben Satz; wahr in jeder Reglerstellung (keine Regler gehen ein)."""
    af, gf, gl = alpha_facts(t), goles_facts(t), glider_facts(t)
    if not all(f"curve_{n}" in af for n in C.TABLE_N):
        return "info", "Die vorgerechnete α-Tabelle fehlt."
    low = [a for a in C.TABLE_ALPHAS if a <= 0.84]
    dense_min = min(af[f"curve_{n}"][a]["dicht"] for n in C.TABLE_N for a in low)
    frozen_max = max(af[f"curve_{n}"][a]["eingefroren"] for n in C.TABLE_N for a in low)
    high = [0.92, 0.94]
    fr_hi = [af[f"curve_{n}"][a]["eingefroren"] for n in C.TABLE_N for a in high]
    mid64, mid128 = af["mid_64"], af["mid_128"]
    r64, r128 = af["mid_range_64"], af["mid_range_128"]
    thr_text = (f"; bei den Dichteschwellen {de(MITTE_SCHWELLEN[0])} bis {de(MITTE_SCHWELLEN[-1])} läge sie zwischen {de(r64[0], 3)} und {de(r64[1], 3)} (N = 64) bzw. zwischen "
                f"{de(r128[0], 3)} und {de(r128[1], 3)} (N = 128), ist also keine scharfe Schwelle") if r64 and r128 else ""
    if threshold_named(t):
        mid_text = (f"Die Mitte des Übergangs (Anteil dicht = ½ bei Dichteschwelle {de(C.DENSE_ABOVE)}, linear zwischen Rasterpunkten im Abstand 0,02) liegt bei α ≈ {de(mid64, 3)} (N = 64) "
                    f"und α ≈ {de(mid128, 3)} (N = 128){thr_text}")
    else:
        mid_text = f"Die Mitte des Übergangs liegt bei α ≈ {de(mid64, 3)} (N = 64) und α ≈ {de(mid128, 3)} (N = 128){thr_text}; eine Schwellenzahl wird nicht genannt"
    low_alphas = ", ".join(de(a) for a in low[:-1]) + " und " + de(low[-1])
    life = (f"**Bei Life auf dem Torus** (Zufallsstart p = {de(C.DEFAULT_P)}, Moore-Nachbarschaft, 16 000 Schritte, Torus 64 × 64 mit {C.TABLE_RUNS[64]} und 128 × 128 mit {C.TABLE_RUNS[128]} Läufen je α) "
            f"**hängt das Langzeitverhalten am Takt:** Bei α = {low_alphas} friert {'in keinem Lauf etwas ein' if frozen_max == 0 else 'höchstens ' + pct(frozen_max, 1) + ' der Läufe ein'}, der Anteil dichter Läufe ist mindestens {de(dense_min)}. "
            f"{mid_text}. Bei α = 0,90 sind {pct(af['curve_64'][0.9]['eingefroren'])} (N = 64) bzw. {pct(af['curve_128'][0.9]['eingefroren'])} (N = 128) der Läufe eingefroren, "
            f"bei α = 0,92 und 0,94 {pct(min(fr_hi))} bis {pct(max(fr_hi))}.")
    goles = (f"**Für symmetrische Schwellennetze** gilt gemessen, was der Satz von Goles sagt: parallel kein Netz mit Periode über 2 in {gf['g_rows_parallel_ok']} von {gf['g_rows']} Messzeilen "
             f"(Zufallsnetze, n = 10, 20, 50), sequentiell Fixpunkt ohne Energieanstieg in {gf['g_nonneg_ok']} von {gf['g_nonneg_rows']} Zeilen mit nichtnegativer Diagonale. "
             f"**Für Life nicht**, weil Life keine Schwellenregel ist (4 × 4-Torus: Perioden 1, 2, 4 und 8).")
    glid = (f"**Ein einzelner Gleiter** überlebt bei α = 0,99 nur in {gl['gl_alpha_0.99']} von {gl['gl_runs']} Läufen {gl['gl_steps']} Schritte ({pct(gl['gl_alpha_0.99'] / gl['gl_runs'], 1)}, Standardfehler {de(100 * binom_se(gl['gl_alpha_0.99'] / gl['gl_runs'], gl['gl_runs']), 1)} Prozentpunkte; Torus {gl['gl_n']} × {gl['gl_n']}, ein Gleiter im leeren Gitter): "
            f"Einfrieren ist nicht Struktur erhalten.")
    return "info", "\n\n".join((life, goles, glid))


# ------------------------------------------------------------------------------------------------ Tabelle „Wo die Annahmen enden“
def limits_rows(t: dict) -> list[tuple[str, str, str]]:
    """Zeilen (Annahme, Was passiert, Wo gemessen) für den Abschnitt „Wo die Annahmen enden“; Zahlen aus den Tabellen."""
    gf, gl, df = goles_facts(t), glider_facts(t), density_facts(t)
    af = alpha_facts(t)
    za = zell_alpha_count(7)
    c64, c128 = af["curve_64"], af["curve_128"]
    rows = [
        ("**Eine Startdichte, zwei Größen:** p = 0,3, Torus 64 × 64 und 128 × 128",
         f"Der Übergang liegt zwischen α = {de(af['plateau_top_64'])} und {de(af['low_64'])} (N = 64) bzw. {de(af['plateau_top_128'])} und {de(af['low_128'])} (N = 128), "
         f"Mitte bei α ≈ {de(af['mid_64'], 3)} bzw. {de(af['mid_128'], 3)} (Dichteschwelle {de(C.DENSE_ABOVE)}; andere Schwellen verschieben die Lage); das ist ein Befund bei dieser Startdichte, keine Naturkonstante. Bei α = 0,90 sind nach 16 000 Schritten {pct(c64[0.90]['eingefroren'])} der Läufe eingefroren (N = 64), aber nur {pct(c128[0.90]['eingefroren'])} (N = 128).",
         "Experiment 2"),
        ("**„Dicht“ = Dichte über 0,10** ist ein schwaches Maß",
         "Es unterscheidet nicht lebendige Struktur von Gitter voller Oszillatoren; „eingefroren“ ist im endlichen Torus absorbierend, die dichte Phase kann nur lange leben.", "Experiment 1 und 2"),
        ("**Einfrieren ist nicht Struktur erhalten**",
         f"Bei α = 0,99 überleben nur {gl['gl_alpha_0.99']} von {gl['gl_runs']} Gleitern 100 Schritte (Torus {gl['gl_n']} × {gl['gl_n']}, ein Gleiter im leeren Gitter); "
         "die Aussage „Asynchronität stabilisiert Life“ braucht Takt, Größe und Maß.", "Experiment 4"),
        ("**Nichtnegative Diagonale** des Schwellennetzes (Satz von Goles, sequentiell)",
         f"Von den {_gz(gf['e3_nets'])} Netzen mit n = 3 (Regel A) haben {_gz(gf['e3_A_neg_bad'])} mit mindestens einer negativen Diagonale mindestens einen Startzustand, der sequentiell "
         "(bei mindestens einer der 6 Reihenfolgen) nicht in einem Fixpunkt endet; Regel B hat keinen Gegenfall. "
         "Die Bedingung ist hinreichend, nicht notwendig.", "Experiment 3"),
        ("**Life ist keine Schwellenregel**",
         f"Auf dem 4 × 4-Torus hat Life Zyklen der Perioden 1, 2, 4 und 8; die Mehrheitsregel auf demselben Torus nur 1 und 2. Der Satz von Goles gilt für Life nicht.", "Experiment 3"),
        ("**Kleine Tori sind keine Modelle großer**", "Alle Zustände auf 3 × 5, 4 × 4 und 4 × 5 sind aufgezählt; was dort gilt, sagt nichts über 64 × 64.", "Experiment 3"),
        ("**Streng gegen großzügig** bei der Dichteaufgabe",
         "Streng (Endzustand ist das Ziel und bleibt es) löst bei N = 7 bis 15 keine der 256 elementaren Regeln die Aufgabe, großzügig (das Ziel wird irgendwann durchlaufen) bei N = 7 vier Regeln; "
         "für N = 17 und 19 sind die 256 Regeln nicht gemessen.", "Experiment 5"),
        ("**Zell-α bei Regel 184** ist keine Fahrzeugreihenfolge",
         f"Die α-Aktualisierung von Regel 184 erhält die Zahl der Einsen nicht (N = 7: für {_gz(za[0])} von {_gz(za[1])} Paaren aus Zustand und Auswahl der aktualisierten Zellen ändert sich die Einsenzahl).",
         "Experiment 5"),
        ("**Rauschen nur nach jedem Schritt, gleich für alle Zellen**", "Mit Rauschen ε = 10⁻² klassifiziert das Paar der Handprobe (N = 51, knapper Start mit 26 oder 25 Einsen, 10 000 Starts) nur noch " + pct(df['d_noise'][4]['success'] / df['d_noise'][4]['runs'], 1) + " der Starts richtig.", "Experiment 5"),
    ]
    return rows


# ------------------------------------------------------------------------------------------------ Mathematik
MATH_LESEHILFE = """
**Gegeben und gesucht.** Gegeben ist ein Zellularautomat mit lokaler Regel und einem Takt; gemessen wird, was nach vielen Schritten übrig ist (eingefroren, dicht, Gleiter vorhanden,
Dichte klassifiziert). Die Formeln sind die **Definitionen**, die der Code umsetzt, keine Herleitung der Ergebnisse.

| Symbol | Bedeutung |
|---|---|
| $x_i \\in \\{0,1\\}$ | Zustand der Zelle $i$ (1 = lebendig) |
| $s_i$ | Zahl lebender Nachbarn (Life) bzw. Feld $\\sum_j W_{ij}x_j - \\theta_i$ (Schwellennetz) |
| $\\alpha$ | Wahrscheinlichkeit, dass eine Zelle in einem Schritt aktualisiert wird |
| $\\varepsilon$ | Wahrscheinlichkeit, dass eine Zelle nach einem Schritt kippt (Rauschen) |
| $W,\\ \\theta$ | symmetrische Gewichtsmatrix und Schwellen des Netzes |
| $N$ | Kantenlänge des Torus bzw. Zellenzahl des Rings |
"""

MATH_LIFE = r"""
**Life (Regel B3/S23, Moore-Nachbarschaft, Torus).** Mit $s_i(x)$ = Zahl lebender unter den 8 Nachbarn von $i$ ist die synchrone Regel

$$ f_i(x) = 1 \iff s_i = 3 \ \lor\ (x_i = 1 \land s_i = 2). $$

**Takt α-asynchron.** Mit unabhängigen $u_i(t) \sim \mathrm{Bernoulli}(\alpha)$ gilt

$$ x_i(t+1) = \begin{cases} f_i(x(t)) & u_i(t) = 1 \\ x_i(t) & u_i(t) = 0. \end{cases} $$

**Rauschen.** Nach jedem Schritt wird jede Zelle unabhängig mit Wahrscheinlichkeit $\varepsilon$ gekippt.

**Eingefroren** heißt $f(x) = x$; ein solches $x$ bleibt unter jedem Takt (auch α-asynchron und sequentiell) unverändert.

**Untergrenze Gleiter.** Ein Gleiter ändert je synchronem Schritt 4 Zellen; ein α-Schritt liefert genau dann das synchrone Ergebnis, wenn alle 4 aktualisiert werden (Wahrscheinlichkeit $\alpha^4$). Nach $t$ Schritten ohne Rauschen bleibt die synchrone Bahn mit Wahrscheinlichkeit

$$ \alpha^{4t} $$

unbeschädigt; die Überlebenswahrscheinlichkeit des Gleiters ist mindestens so groß (ein beschädigter Gleiter kann überleben oder wieder zusammenfinden). Die App zeigt Messung und Untergrenze nebeneinander.
"""

MATH_GOLES = r"""
**Schwellennetz (Satz von Goles).** Symmetrisches $W \in \mathbb{Z}^{n \times n}$, Schwellen $\theta \in \mathbb{Z}^n$, Feld $s_i = \sum_j W_{ij} x_j - \theta_i$.

$$ \text{Regel A: } x_i' = [\,s_i \ge 0\,] $$

$$ \text{Regel B: } x_i' = \begin{cases} 1 & s_i > 0 \\ 0 & s_i < 0 \\ x_i & s_i = 0. \end{cases} $$

**Verdoppelte Energie.**

$$ 2E(x) = -x^{\top} W x + 2\,\theta^{\top} x. $$

Aktualisiert man nur Knoten $i$ und ist $d = x_i' - x_i$, so ändert sich die Energie um

$$ \Delta(2E) = -2\,d\,s_i - W_{ii}\,d^2. $$

Bei $W_{ii} \ge 0$ ist das nie positiv; bei $W_{ii} < 0$ kann es positiv sein (Regel A, $s_i = 0$, $d = 1$). Der Satz sagt: **parallel** endet jede Bahn in einem Fixpunkt oder Zweierzyklus; **sequentiell** bei nichtnegativer Diagonale in einem Fixpunkt.
Die App zählt das nach (zufällige Netze mit Gewichten in $\{-1,0,1\}$, vollständige Aufzählung für $n = 3$ und $n = 4$), sie beweist es nicht.
"""

MATH_DENSITY = r"""
**Dichteklassifikation auf dem Ring** (Indizes modulo $N$, $N$ ungerade). Ziel: $x^{\ast}_i = 1$ für alle $i$, wenn $\sum_i x_i > N/2$, sonst $x^{\ast}_i = 0$ für alle $i$.

$$ \text{Regel 184: } x_i' = x_{i-1}\,(1 - x_i) + x_i\,x_{i+1} $$

$$ \text{Regel 232: } x_i' = [\,x_{i-1} + x_i + x_{i+1} \ge 2\,] $$

Regel 184 verschiebt Einsen nach rechts und erhält $\sum_i x_i$; Regel 232 ist die Mehrheit aus drei Zellen. Das **Paar** $(t_1, t_2)$ bedeutet $t_1$ Schritte Regel 184, dann $t_2$ Schritte Regel 232.

**GKL (Radius 3):** $x_i' = \mathrm{maj}(x_i, x_{i-1}, x_{i-3})$ falls $x_i = 0$, sonst $\mathrm{maj}(x_i, x_{i+1}, x_{i+3})$.

**Streng:** der Zustand zur Zeit $2N$ ist das Ziel und bleibt es bis $3N$. **Großzügig:** das Ziel wird irgendwann bis zur Zeit $2N$ durchlaufen.
"""

LITERATUR = """
**Literatur** (aus der Literatur, nur Zusammenfassungen gelesen, Zahlen daraus werden hier nicht verwendet):
Bersini, Detours: „Asynchrony induces stability in cellular automata based models“ (Artificial Life IV, 1994), von Fatès in „Does Life resist asynchrony?“ (2010) infrage gestellt;
Blok, Bergersen: „Synchronous versus asynchronous updating in the ‚game of Life‘“ (Phys. Rev. E 59, 1999) beschreibt einen kritischen Übergang beim Anteil der aktualisierten Zellen;
Fatès, Morvan: „Perturbing the topology of the Game of Life increases its robustness to asynchrony“ (ACRI 2004). Der Satz von Goles ist nur als Suchtreffer bekannt (Original nicht gelesen); die App zählt ihn nach.
"""

AUTHORSHIP = ("Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung ist automatisiert (Tests gegen unabhängige Referenzrechnungen) und stichprobenartig von Hand.")

__all__ = ["HOW", "INTRO", "LITERATUR", "MATH_DENSITY", "MATH_GOLES", "MATH_LESEHILFE", "MATH_LIFE", "MODELL_HINWEIS", "alpha_facts", "density_facts", "glider_facts", "goles_facts",
           "limits_rows", "gde"]
