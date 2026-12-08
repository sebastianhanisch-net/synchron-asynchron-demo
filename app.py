"""Synchron, asynchron, mit Rauschen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Fünf Experimente: Life unter drei Takten, der α-Übergang (eingefrorene Tabelle plus Live-Punkt), der Satz von Goles zum Nachzählen, ein Gleiter unter Takt und Rauschen,
die Dichteklassifikation auf dem Ring. Alles Modell mit erfundenen Zufallsdaten; Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import numpy as np
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import sya_constants as C
import sya_density as D
import sya_evaluation as E
import sya_goles as G
import sya_life as L
import sya_text as X
import sya_visualization as V
from sya_layout import dunkles_design, kopf_css
from sya_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    options,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from sya_stream import Streams, run_seeds
from sya_tables import load_tables

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Synchron, asynchron, mit Rauschen – Sebastian Hanisch", layout="wide")

SEED_OFFSET = {"life": 1_000, "live": 2_000, "goles": 3_000, "glider": 4_000, "sample": 5_000}


# ------------------------------------------------------------------------------------------------ gerechnete Teile (gecacht)
@st.cache_data(show_spinner=False)
def _life(scheme: str, n: int, p: float, alpha: float, steps: int, seed: int):
    used, _ = E.budget_steps(scheme, C.LIVE_RUNS, n, steps)
    res = L.simulate(scheme, n, run_seeds(seed + SEED_OFFSET["life"], C.LIVE_RUNS), used, p, alpha, 0.0, checks=(used,), record=True)
    return res, used


@st.cache_data(show_spinner=False)
def _live_point(alpha: float, n: int, t: int, seed: int):
    used, _ = E.budget_steps("alpha", C.LIVE_RUNS, n, t)
    res = L.simulate("alpha", n, run_seeds(seed + SEED_OFFSET["live"], C.LIVE_RUNS), used, C.DEFAULT_P, alpha, 0.0, checks=(used,))
    shares = L.classify(res, used)
    shares["alpha"] = alpha
    return shares, used


@st.cache_data(show_spinner=False)
def _goles(n: int, dens: float, diag: str, rule: str, order: str, seed: int):
    seeds = run_seeds(seed + SEED_OFFSET["goles"], C.G_NETS)
    row = G.evaluate(n, dens, diag, rule, order, C.G_NETS, seeds)
    one = Streams(seeds[:1])  # das erste Netz der Messung (jeder Lauf hat seinen eigenen Strom)
    w, theta = G.make_nets(one, n, dens, diag)
    x0 = one.below_threshold(n, 0.5).astype(int)
    sweeps = 6
    orders = [list(range(n))] * sweeps if order == "fixed" else [list(map(int, o)) for o in (one.permutations(n)[0] for _ in range(sweeps))]
    trace = G.energy_trace(w[0], theta[0], x0[0], rule, orders, sweeps)
    return row, trace


@st.cache_data(show_spinner=False)
def _glider(alpha: float, eps: float, steps: int, seed: int):
    return L.glider_survival(C.GL_N, run_seeds(seed + SEED_OFFSET["glider"], C.GL_RUNS), steps, alpha, eps)


@st.cache_data(show_spinner=False)
def _pair_correct(n: int, t1: int, t2: int) -> int:
    return D.pair_correct(n, t1, t2)


@st.cache_data(show_spinner=False)
def _single_rules(n: int):
    return D.single_rules(n)


@st.cache_data(show_spinner=False)
def _sample(n: int, kind: str, eps: float, seed: int):
    runs = C.D_STARTS
    base = seed + SEED_OFFSET["sample"]
    pair = D.classify_sample(Streams(run_seeds(base, runs)), n, kind, "pair", eps)
    gkl = D.classify_sample(Streams(run_seeds(base + 1, runs)), n, kind, "gkl", eps)
    return round(pair * runs), round(gkl * runs), runs


def _show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


def _g(x: float) -> str:
    return E.gde(x)


tables = load_tables()

# ------------------------------------------------------------------------------------------------ Kopf und Einleitung
# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sya_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Synchron, asynchron, mit Rauschen")
st.markdown(X.INTRO)
st.caption(X.MODELL_HINWEIS)

with st.expander("So funktioniert Synchron, asynchron, mit Rauschen", expanded=True):
    st.markdown(X.HOW)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

# ------------------------------------------------------------------------------------------------ Seitenleiste
with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben

    st.header("⚙️ Experiment 1: Life unter drei Takten")
    e1_scheme = st.selectbox("Takt", options("e1_scheme"), key="e1_scheme", help="Wann die Zellen umschalten: alle gleichzeitig, je Schritt jede mit Wahrscheinlichkeit α, oder nacheinander in zufälliger Reihenfolge.")
    scheme = C.SCHEME_KEYS[e1_scheme]
    if scheme == "alpha":  # nur beim Takt α-asynchron hat α eine Wirkung; bei den anderen Takten bleibt der Regler weg, statt ohne Wirkung dazustehen
        e1_alpha = st.slider("α (Anteil aktualisierter Zellen je Schritt)", *bounds("e1_alpha"), step=0.01, key="e1_alpha",
                             help="Je Schritt aktualisiert jede Zelle mit dieser Wahrscheinlichkeit; α = 1 ist synchron.")
    else:
        st.caption("α (Anteil aktualisierter Zellen) erscheint beim Takt α-asynchron.")
        e1_alpha = float(st.session_state["e1_alpha"])
    e1_p = st.slider("Startdichte p", *bounds("e1_p"), step=0.01, key="e1_p", help="Jede Zelle lebt am Anfang mit dieser Wahrscheinlichkeit.")
    e1_n = st.select_slider("Torus N × N", options=options("e1_n"), key="e1_n")
    e1_steps = st.select_slider("Schritte (bei zufällig sequentiell: Durchläufe)", options=options("e1_steps"), key="e1_steps",
                                help="Das Rechenbudget kürzt, wenn Läufe × Schritte × N² zu groß wird; die Anzeige nennt die tatsächlich gerechnete Zahl.")

    st.header("⚙️ Experiment 2: α-Übergang")
    e2_n = st.radio("Torus der Tabelle", options("e2_n"), key="e2_n", horizontal=True, format_func=lambda n: f"{n} × {n}")
    e2_t = st.select_slider("Prüfzeit der Tabelle (Schritte)", options=options("e2_t"), key="e2_t", format_func=E.thousands)
    e2_live_alpha = st.slider("α des Live-Punkts", *bounds("e2_live_alpha"), step=0.01, key="e2_live_alpha")
    e2_live_n = st.selectbox("Torus des Live-Punkts", options("e2_live_n"), key="e2_live_n", format_func=lambda n: f"{n} × {n}")

    st.header("⚙️ Experiment 3: Satz von Goles")
    g_n = st.slider("Knoten n", *bounds("g_n"), key="g_n")
    g_dens = st.slider("Kantendichte", *bounds("g_dens"), step=0.1, key="g_dens", help="Wahrscheinlichkeit, dass zwischen zwei Knoten eine Kante (Gewicht −1 oder +1) steht.")
    g_diag = st.selectbox("Diagonale des Gewichts", options("g_diag"), key="g_diag", help="Selbstgewicht jedes Knotens; die Zusage des Satzes (sequentiell Fixpunkt) gilt bei nichtnegativer Diagonale.")
    g_rule = st.radio("Regel", options("g_rule"), key="g_rule")
    g_order = st.radio("Reihenfolge (sequentiell)", options("g_order"), key="g_order")

    st.header("⚙️ Experiment 4: Gleiter")
    gl_alpha = st.select_slider("α", options=options("gl_alpha"), key="gl_alpha", format_func=lambda a: E.de(a, 3))
    gl_eps = st.select_slider("Rauschen ε", options=options("gl_eps"), key="gl_eps", format_func=_g)
    gl_steps = st.slider("Schritte", *bounds("gl_steps"), step=10, key="gl_steps")

    st.header("⚙️ Experiment 5: Dichteaufgabe")
    st.markdown("**Exakt (alle Zustände des Rings)**")
    d_n = st.selectbox("Ring N (ungerade)", options("d_n"), key="d_n")
    d_t1 = st.slider("t1: Schritte Regel 184", *bounds("d_t1"), key="d_t1")
    d_t2 = st.slider("t2: Schritte Regel 232", *bounds("d_t2"), key="d_t2")
    st.markdown("**Stichprobe (1 000 Starts, großer Ring)**")
    d_ns = st.selectbox("Ring N der Stichprobe", options("d_ns"), key="d_ns")
    d_eps = st.select_slider("Rauschen ε", options=options("d_eps"), key="d_eps", format_func=_g)
    d_start = st.selectbox("Start", options("d_start"), key="d_start")

    st.header("🎲 Zufall")
    seed = st.number_input("Zufalls-Seed", *bounds("seed"), key="seed", step=1)
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)

sync_query_params({k: st.session_state[k] for k in (
    "e1_scheme", "e1_alpha", "e1_p", "e1_n", "e1_steps", "e2_n", "e2_t", "e2_live_alpha", "e2_live_n", "g_n", "g_dens", "g_diag", "g_rule", "g_order",
    "gl_alpha", "gl_eps", "gl_steps", "d_n", "d_t1", "d_t2", "d_ns", "d_eps", "d_start", "seed")})
seed = int(seed)

# ------------------------------------------------------------------------------------------------ Kernfrage
st.markdown("## ❓ Kernfrage: Hängt das Langzeitverhalten an der Uhr?")
_show(X.verdict_core(tables))
st.markdown("---")

# ------------------------------------------------------------------------------------------------ Experiment 1
st.subheader("🔬 Experiment 1: Eine Regel, drei Takte (live)")
st.caption(f"{C.LIVE_RUNS} Läufe live, Torus {e1_n} × {e1_n}, Startdichte {E.de(e1_p)}, Zufalls-Seed {seed}. Eingefroren = Fixpunkt der synchronen Regel (geprüft alle {C.CHECK_EVERY} Schritte). "
           "Kreuze im Diagramm markieren, wann ein Lauf einfriert.")
alpha_eff = float(e1_alpha) if scheme == "alpha" else 1.0
_used_preview, _cut_preview = E.budget_steps(scheme, C.LIVE_RUNS, int(e1_n), int(e1_steps))
with st.spinner(f"Rechne {C.LIVE_RUNS} Läufe, {E.thousands(_used_preview)} {'Durchläufe' if scheme == 'zufaellig' else 'Schritte'} (lokal höchstens einige Sekunden) …"):
    res, used = _life(scheme, int(e1_n), float(e1_p), alpha_eff, int(e1_steps), seed)
frozen = int((res.frozen_t >= 0).sum())
unit = "Durchläufe" if scheme == "zufaellig" else "Schritte"
m1, m2, m3 = st.columns(3)
m1.metric("Eingefroren", f"{frozen} von {C.LIVE_RUNS}", delta=f"nach {E.thousands(used)} {unit}", delta_color="off")
m2.metric("Dichte am Ende (Median)", E.de(float(np.median(res.density[:, -1]))), delta="Anteil lebender Zellen", delta_color="off")
m3.metric("Gerechnet", f"{E.thousands(used)} {unit}", delta="gekürzt durch das Rechenbudget" if used < int(e1_steps) else "wie gewählt", delta_color="off")
st.plotly_chart(V.density_figure(res.density, res.frozen_t, unit), width="stretch", key="e1_density")
run_no = st.selectbox("Lauf im Gitterbild", list(range(1, C.LIVE_RUNS + 1)), key="e1_run")
i = int(run_no) - 1
c1, c2 = st.columns(2)
c1.image(V.grid_image(res.start[i]), caption=f"Lauf {run_no}: Start (dunkel = lebendig, hell = tot), Dichte {E.de(float(res.start[i].mean()), 3)}")
fz = int(res.frozen_t[i])
c2.image(V.grid_image(res.final[i]), caption=(f"Lauf {run_no}: eingefroren bei {fz} {unit} (Fixpunkt), Dichte {E.de(float(res.final[i].mean()), 3)}" if fz >= 0
                                              else f"Lauf {run_no}: nach {E.thousands(used)} {unit} (nicht eingefroren), Dichte {E.de(float(res.final[i].mean()), 3)}"))
_show(E.verdict_clock(scheme, float(e1_alpha), int(e1_n), float(e1_p), C.LIVE_RUNS, frozen, used, int(e1_steps)))
st.markdown("---")

# ------------------------------------------------------------------------------------------------ Experiment 2
st.subheader("🔬 Experiment 2: Wo kippt α-asynchron? (eingefrorene Tabelle, dazu ein Live-Punkt)")
if "alpha" not in tables:
    st.warning("Die vorgerechnete Tabelle `data/sya_tables.json` enthält den α-Übergang nicht.")
else:
    runs_tab = C.TABLE_RUNS[int(e2_n)]
    st.caption(f"Vorgerechnet: Torus {e2_n} × {e2_n}, Startdichte {E.de(C.DEFAULT_P)}, {runs_tab} Läufe je α, Prüfzeit {E.thousands(int(e2_t))} Schritte. Die Balken sind Binomial-Standardfehler eines Anteils aus {runs_tab} Läufen. "
               f"Das Experiment ist ein Befund bei einer Startdichte, zwei Größen und der Dichteschwelle {E.de(C.DENSE_ABOVE)} für „dicht“, keine Schwellenzahl.")
    key_live = (float(e2_live_alpha), int(e2_live_n), int(e2_t), seed)
    live_shares = None
    stored = st.session_state.get("e2_live")
    if stored and stored["key"] == key_live:
        live_shares = stored["shares"]
    curve = E.alpha_curve(tables, int(e2_n), int(e2_t))
    st.plotly_chart(V.transition_figure(curve, live_shares), width="stretch", key="e2_transition")
    used_live, cut_live = E.budget_steps("alpha", C.LIVE_RUNS, int(e2_live_n), int(e2_t))
    if st.button(f"Live-Punkt rechnen: α = {E.de(e2_live_alpha)}, Torus {e2_live_n} × {e2_live_n}, {C.LIVE_RUNS} Läufe, bis {E.thousands(used_live)} Schritte", key="e2_live_button"):
        with st.spinner("Rechne 10 Läufe (lokal höchstens etwa 10 s; auf Streamlit Cloud ist das nicht gemessen) …"):
            shares, used_done = _live_point(float(e2_live_alpha), int(e2_live_n), int(e2_t), seed)
        st.session_state["e2_live"] = {"key": key_live, "shares": shares}
        live_shares = shares
        st.rerun()
    if stored and not live_shares:
        st.caption("Die Einstellungen haben sich seit dem letzten Live-Punkt geändert; der Live-Punkt ist ausgeblendet (neu rechnen).")
    if live_shares:
        extra = f" (gekürzt vom Rechenbudget von {E.thousands(int(e2_t))} auf {E.thousands(used_live)} Schritte)" if cut_live else ""
        st.info(f"Live-Punkt: α = {E.de(live_shares['alpha'])}, Torus {e2_live_n} × {e2_live_n}, {live_shares['runs']} Läufe, nach {E.thousands(used_live)} Schritten{extra}: "
                f"dicht {E.de(live_shares['dicht'])}, eingefroren {E.de(live_shares['eingefroren'])}, aktiv-dünn {E.de(live_shares['aktiv_duenn'])} (offene Marken im Diagramm; nicht mit der Tabelle von Torus {e2_n} × {e2_n} zu verwechseln).")
    st.dataframe([{"α": E.de(r["alpha"]), "dicht": E.de(r["dicht"]), "eingefroren": E.de(r["eingefroren"]), "aktiv, dünn": E.de(r["aktiv_duenn"]),
                   "Läufe": r["runs"], "dicht (Läufe)": r["dense_n"], "eingefroren (Läufe)": r["frozen_n"]} for r in curve], hide_index=True, width="stretch")
    _show(E.verdict_transition(tables, int(e2_n), int(e2_t)))
    with st.expander("Stationarität: gleiche Anteile bei t = 8 000 und t = 16 000?"):
        st.markdown(f"Kriterium, vor der Messung festgelegt: Der Anteil dicht ändert sich zwischen t = 8 000 und t = 16 000 um höchstens {E.de(C.STATIONARY_TOL)}. Wo das verletzt ist, ist die Zahl keine stationäre Größe.")
        st.dataframe([{"α": E.de(s["alpha"]), "dicht bei 8 000": E.de(s["dense8"]), "dicht bei 16 000": E.de(s["dense16"]), "Änderung": E.de(s["delta"]),
                       "eingefroren bei 8 000": E.de(s["frozen8"]), "eingefroren bei 16 000": E.de(s["frozen16"]), "stationär": "ja" if s["stationary"] else "nein"}
                      for s in E.stationarity(tables, int(e2_n))], hide_index=True, width="stretch")
st.markdown("---")

# ------------------------------------------------------------------------------------------------ Experiment 3
st.subheader("🔬 Experiment 3: Satz von Goles nachzählen")
diag_key = C.DIAG_KEYS[g_diag]
rule_key = "A" if g_rule == C.RULE_OPTIONS[0] else "B"
order_key = "random" if g_order == C.ORDER_OPTIONS[0] else "fixed"
st.caption(f"Live: {C.G_NETS} Zufallsnetze, n = {g_n} Knoten, Kantendichte {E.de(g_dens, 1)}, Gewichte −1/0/1, Schwellen −1/0/1, ein zufälliger Start je Netz (Dichte ½). "
           "Parallel = alle Knoten gleichzeitig, sequentiell = Knoten für Knoten mit sofortiger Wirkung. Dazu Zahl der Netze mit Periode 1, 2 und länger, Fixpunkte und Energieanstiege.")
row, trace = _goles(int(g_n), float(g_dens), diag_key, rule_key, order_key, seed)
st.plotly_chart(V.goles_figure(row), width="stretch", key="g_bars")
_show(E.verdict_goles(row, diag_key))
rises = sum(1 for a, b in zip(trace, trace[1:]) if b > a)
st.plotly_chart(V.energy_figure(trace, int(g_n)), width="stretch", key="g_energy")
st.caption(f"Netz 1 dieser Messung, sequentiell ({g_order}): die verdoppelte Energie 2E stieg bei {rises} von {len(trace) - 1} Einzelaktualisierungen. "
           "Bei nichtnegativer Diagonale steigt sie nie; fällt sie nicht mehr, ist ein Fixpunkt erreicht.")
gf = X.goles_facts(tables)
with st.expander("Eingefroren: 26 Messzeilen, Gegenproben und vollständige Aufzählungen"):
    st.markdown(f"**Zufallsnetze** ({gf['g_rows']} Zeilen mit je {gf['g_nets_min']} bis {_g(gf['g_nets_max'])} Netzen; Zufalls-Seeds fest, `tools/sya_make_tables.py --check`).")
    st.dataframe([{"n": r["n"], "Kantendichte": E.de(r["dens"], 1), "Diagonale": C.DIAG_LABELS[r["diag"]], "Regel": r["rule"], "Netze": r["nets"], "parallel Fixpunkt": r["p1"],
                   "Zweierzyklus": r["p2"], "länger": r["longer"], "zufällig: Fixpunkt": r["random_fixed"], "fest: Fixpunkt": r["fixed_fixed"],
                   "Energie gestiegen (zufällig / fest)": f"{r['random_increased']} / {r['fixed_increased']}"} for r in tables["goles"]["rows"]], hide_index=True, width="stretch")
    st.markdown("**Gegenproben** (n = 10, 2 000 Netze, eigene Zufalls-Seeds): negative Diagonale.")
    st.dataframe([{"Kantendichte": E.de(r["dens"], 1), "Diagonale": C.DIAG_LABELS[r["diag"]], "Regel": r["rule"], "Netze": r["nets"], "parallel Fixpunkt": r["p1"], "Zweierzyklus": r["p2"],
                   "länger": r["longer"], "zufällig: Fixpunkt": r["random_fixed"], "fest: Fixpunkt": r["fixed_fixed"],
                   "Energie gestiegen (zufällig / fest)": f"{r['random_increased']} / {r['fixed_increased']}"} for r in tables["goles"]["diag_rows"]], hide_index=True, width="stretch")
    st.markdown(f"**Vollständige Aufzählung, n = 3** ({_g(gf['e3_nets'])} Netze mit Diagonale −1, 0 oder 1 je Knoten, alle 8 Zustände, alle 6 Reihenfolgen): parallel größte Periode {gf['e3_period']}. "
                f"Netze mit mindestens einem Startzustand, der sequentiell (bei mindestens einer der 6 Reihenfolgen) nicht in einem Fixpunkt endet: Regel A mit nichtnegativer Diagonale {gf['e3_A_nonneg_bad']}; mit mindestens einer negativen Diagonale {E.thousands(gf['e3_A_neg_bad'])}; "
                f"durchweg −1: {gf['e3_allneg_bad']} von {gf['e3_allneg_nets']}; Regel B: {gf['e3_B_bad']}. "
                f"**n = 4, Diagonale 0** ({E.thousands(gf['e4_nets'])} Netze): parallel Periode höchstens {gf['e4_period']}, sequentiell in den Reihenfolgen 0123 und 3210 {gf['e4_bad']} Netze mit einem Startzustand, der nicht in einem Fixpunkt endet.")
st.markdown("**Gegenfall Life:** Life ist keine Schwellenregel. Auf kleinen Tori sind alle Zustände aufgezählt; Zahl der Zustände je Periode des Endzyklus (Zustände samt Vorläufern, nicht Zyklen):")
tor_rows = []
for key_t, label in (("3x5", "3 × 5"), ("4x4", "4 × 4"), ("4x5", "4 × 5")):
    tor = gf[f"torus_{key_t}"]
    lp = ", ".join(f"Periode {k}: {E.thousands(v)}" for k, v in sorted(tor["life_periods"].items(), key=lambda kv: int(kv[0])))
    mp = ", ".join(f"Periode {k}: {E.thousands(v)}" for k, v in sorted(tor["majority_periods"].items(), key=lambda kv: int(kv[0])))
    tor_rows.append({"Torus": label, "Zustände": E.thousands(tor["states"]), "Life": lp, "Mehrheitsregel (Vergleich)": mp,
                     "Life sequentiell (Zeilenreihenfolge): Fixpunkt in": f"{E.thousands(tor['life_fixed_order_fixpoints'])} Zuständen",
                     "Mehrheit sequentiell: Fixpunkt in": f"{E.thousands(tor['majority_fixed_order_fixpoints'])} Zuständen"})
st.dataframe(tor_rows, hide_index=True, width="stretch")
st.caption("Mehrheitsregel: Zelle plus 4 Nachbarn, neu 1 bei mindestens 3 Einsen (ein symmetrisches Schwellennetz). Kleine Tori sind keine Modelle großer Tori.")
st.markdown("---")

# ------------------------------------------------------------------------------------------------ Experiment 4
st.subheader("🔬 Experiment 4: Ein Gleiter unter Takt und Rauschen")
st.caption(f"Live: {C.GL_RUNS} Läufe, ein Gleiter im sonst leeren Torus {C.GL_N} × {C.GL_N}. Als Gleiter zählt eine abgetrennte Gruppe aus genau 5 Zellen in einer der Phasen und Lagen des Gleiters. "
           "Die Untergrenze α^(4t) (Wahrscheinlichkeit, dass die synchrone Bahn unbeschädigt bleibt) ist nur ohne Rauschen gerechnet und keine Messung.")
times, shares_g = _glider(float(gl_alpha), float(gl_eps), int(gl_steps), seed)
st.plotly_chart(V.glider_figure(times, shares_g, float(gl_alpha), C.GL_RUNS), width="stretch", key="gl_chart")
_show(E.verdict_glider(float(gl_alpha), float(gl_eps), times[-1], round(shares_g[-1] * C.GL_RUNS), C.GL_RUNS, C.GL_N))
glf = tables["glider"]
with st.expander(f"Eingefroren: {glf['runs']} Läufe, Torus {glf['n']} × {glf['n']}, {glf['steps']} Schritte"):
    tt = glf["alpha"][0]["times"]
    st.markdown("**Takt (ε = 0):** Zahl der Läufe mit Gleiter zu den Zeiten t.")
    st.dataframe([{"α": E.de(r["alpha"], 3), **{f"t = {t}": v for t, v in zip(tt, r["with_glider"])}, "Untergrenze α^(4·100)": E.pct(E.glider_approx(r["alpha"], 100), 1)} for r in glf["alpha"]],
                 hide_index=True, width="stretch")
    st.markdown("**Rauschen (α = 1):** Zahl der Läufe mit Gleiter zu den Zeiten t.")
    st.dataframe([{"ε": _g(r["eps"]), **{f"t = {t}": v for t, v in zip(tt, r["with_glider"])}} for r in glf["noise"]], hide_index=True, width="stretch")
st.markdown("---")

# ------------------------------------------------------------------------------------------------ Experiment 5
st.subheader("🔬 Experiment 5: Die Dichteaufgabe auf dem Ring")
st.caption("Aufgabe: alles 1, wenn mehr als die Hälfte der Zellen 1 ist, sonst alles 0. Ein Paar (t1, t2) heißt: t1 Schritte Regel 184, dann t2 Schritte Regel 232. "
           "**Exakt** heißt: alle 2^N Zustände des Rings sind aufgezählt, keine Stichprobe.")
exact = tables["density"]["exact"][str(int(d_n))]
pair_tab = {int(k): v for k, v in exact["table"].items()}
correct = _pair_correct(int(d_n), int(d_t1), int(d_t2))
st.plotly_chart(V.pair_figure(pair_tab), width="stretch", key="d_pairs")
st.caption(f"Balken: zu jedem t1 das kleinste t2 bis N + 1 = {int(d_n) + 1}, bei dem alle {E.thousands(1 << int(d_n))} Zuständen richtig klassifiziert sind; ohne Balken gelingt es bis dahin nicht (vorgerechnet, eingefroren).")
_show(E.verdict_pair(int(d_n), int(d_t1), int(d_t2), correct, tuple(exact["smallest"])))
st.markdown("**Alle 256 elementaren Regeln einzeln**")
if int(d_n) <= C.D_RULES_LIVE:
    single = _single_rules(int(d_n))
else:
    single = tables["density"]["single"].get(str(int(d_n)))
_show(E.verdict_single_rules(int(d_n), single))
st.markdown("**Stichprobe auf einem großen Ring (1 000 Starts), Paar der Handprobe gegen GKL**")
kind = "bernoulli" if d_start == C.D_START_OPTIONS[0] else "knapp"
pair_ok, gkl_ok, runs_s = _sample(int(d_ns), kind, float(d_eps), seed)
_show(E.verdict_sample(int(d_ns), runs_s, kind, float(d_eps), pair_ok, gkl_ok))
dfx = X.density_facts(tables)
with st.expander("Eingefroren: 10 000 Starts, Rauschen, kleinstes Paar je N"):
    st.dataframe([{"N": n, "kleinstes Paar (t1, t2)": f"({dfx['d_smallest'][n][0]}, {dfx['d_smallest'][n][1]})", "Zustände": E.thousands(1 << n),
                   "Handpaar ((N−1)/2, (N+1)/2) richtig": E.thousands(tables["density"]["exact"][str(n)]["hand_pair_correct"])} for n in dfx["d_sizes"]], hide_index=True, width="stretch")
    st.dataframe([{"N": int(n), "Starts": r["runs"], "Paar (Bernoulli-½-Start)": E.pct(r["pair_bernoulli"] / r["runs"], 1), "Paar (knapp)": E.pct(r["pair_knapp"] / r["runs"], 1),
                   "GKL (Bernoulli-½-Start, 2N Schritte)": E.pct(r["gkl_bernoulli"] / r["runs"], 1)} for n, r in sorted(dfx["d_sample"].items(), key=lambda kv: int(kv[0]))],
                 hide_index=True, width="stretch")
    st.markdown("**Rauschen** (N = 51, 26 Einsen oder 25 Einsen, Paar (25, 26), kein Rauschen nach dem letzten Schritt):")
    st.dataframe([{"ε": _g(r["eps"]), "Starts": r["runs"], "Erfolg": E.pct(r["success"] / r["runs"], 1)} for r in dfx["d_noise"]], hide_index=True, width="stretch")
st.markdown("---")

# ------------------------------------------------------------------------------------------------ Grenzen
st.subheader("🚧 Wo die Annahmen enden")
st.markdown("| Annahme | Was passiert, wenn sie verletzt ist | Wo gemessen |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in X.limits_rows(tables)))
st.markdown(X.LITERATUR)
st.caption(X.AUTHORSHIP)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(X.MATH_LESEHILFE)
    st.markdown(X.MATH_LIFE)
    st.markdown(X.MATH_GOLES)
    st.markdown(X.MATH_DENSITY)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
