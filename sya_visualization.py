"""Darstellung: Gitterbild (st.image), Plotly-Figuren mit festen Achsen. Alle Zahlen kommen aus der Rechnung, die Figuren rechnen nichts selbst."""

import numpy as np
import plotly.graph_objects as go

import sya_constants as C
from sya_evaluation import binom_se, glider_approx

_FONT = dict(size=13)


def _layout(fig: go.Figure, xtitle: str, ytitle: str, height: int = 340, yrange=None, xrange=None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=30, b=45), font=_FONT, legend=dict(orientation="h", y=-0.28),
                      xaxis=dict(title=xtitle, fixedrange=True), yaxis=dict(title=ytitle, fixedrange=True))
    if yrange:
        fig.update_yaxes(range=list(yrange))
    if xrange:
        fig.update_xaxes(range=list(xrange))
    return fig


def grid_image(g: np.ndarray, target_px: int = 360) -> np.ndarray:
    """Ein Gitter 0/1 als Bild: lebende Zellen dunkelgrün, tote hell (der Helligkeitsunterschied zeigt den Zustand, nicht nur die Farbe)."""
    n = g.shape[0]
    scale = max(1, target_px // max(n, 1))
    alive = np.array([47, 107, 101], dtype=np.uint8)
    dead = np.array([243, 241, 234], dtype=np.uint8)
    rgb = np.where(g[:, :, None] == 1, alive, dead).astype(np.uint8)
    return np.kron(rgb, np.ones((scale, scale, 1), dtype=np.uint8))


def density_figure(density: np.ndarray, frozen_t: np.ndarray, unit: str) -> go.Figure:
    """Dichte über der Zeit, ein Linienzug je Lauf; ein Lauf, der einfriert, endet mit einem Kreuz bei der Einfrierzeit."""
    fig = go.Figure()
    t = np.arange(density.shape[1])
    for r in range(density.shape[0]):
        frozen = frozen_t[r] >= 0
        end = int(frozen_t[r]) if frozen else density.shape[1] - 1
        fig.add_trace(go.Scatter(x=t[: end + 1], y=density[r, : end + 1], mode="lines", line=dict(width=1.3), opacity=0.85,
                                 name=f"Lauf {r + 1}" + (f" (eingefroren bei {int(frozen_t[r])})" if frozen else ""), legendgroup=str(r), showlegend=False,
                                 hovertemplate=f"Lauf {r + 1}: Dichte %{{y:.3f}} bei %{{x}}<extra></extra>"))
        if frozen:
            fig.add_trace(go.Scatter(x=[end], y=[density[r, end]], mode="markers", marker=dict(symbol="x", size=9, color="#B5483A"), showlegend=False,
                                     hovertemplate=f"Lauf {r + 1} eingefroren bei {end}<extra></extra>"))
    return _layout(fig, f"Zeit ({unit})", "Dichte lebender Zellen", yrange=(0, max(0.65, float(density.max()) + 0.02)))


def transition_figure(curve: list[dict], live: dict | None = None) -> go.Figure:
    """Anteil dicht, eingefroren und aktiv-dünn gegen α (Fehlerbalken: Binomial-Standardfehler); live: ein zusätzlicher Punkt je Kurve."""
    fig = go.Figure()
    runs = curve[0]["runs"]
    a = [r["alpha"] for r in curve]
    for key, name, color, sym in (("dicht", "dicht", C.COLOR_DENSE, "circle"), ("eingefroren", "eingefroren", C.COLOR_FROZEN, "square"),
                                  ("aktiv_duenn", "aktiv, dünn", C.COLOR_SPARSE, "diamond")):
        y = [r[key] for r in curve]
        fig.add_trace(go.Scatter(x=a, y=y, mode="lines+markers", name=name, line=dict(color=color), marker=dict(symbol=sym, size=7),
                                 error_y=dict(type="data", array=[binom_se(v, runs) for v in y], visible=True, thickness=1)))
    if live:
        for key, name, color, sym in (("dicht", "dicht (live)", C.COLOR_DENSE, "circle-open"), ("eingefroren", "eingefroren (live)", C.COLOR_FROZEN, "square-open"),
                                      ("aktiv_duenn", "aktiv, dünn (live)", C.COLOR_SPARSE, "diamond-open")):
            fig.add_trace(go.Scatter(x=[live["alpha"]], y=[live[key]], mode="markers", name=name, marker=dict(color=color, symbol=sym, size=13, line=dict(width=2)),
                                     error_y=dict(type="data", array=[binom_se(live[key], live["runs"])], visible=True, thickness=1)))
    return _layout(fig, "α (Anteil der Zellen, die je Schritt aktualisiert werden)", "Anteil der Läufe", height=360, yrange=(-0.05, 1.08))


def goles_figure(row: dict) -> go.Figure:
    """Zählung der Netze: parallel nach Periode, sequentiell nach Fixpunkt."""
    nets = row["nets"]
    cats = ["parallel: Fixpunkt", "parallel: Zweierzyklus", "parallel: länger", "sequentiell: Fixpunkt", "sequentiell: kein Fixpunkt", "Energie gestiegen"]
    vals = [row["p1"], row["p2"], row["longer"], row["fixed"], nets - row["fixed"], row["increased"]]
    fig = go.Figure(go.Bar(x=cats, y=vals, text=[str(v) for v in vals], textposition="outside", marker_color=[C.COLOR_DENSE, C.COLOR_LINE, C.COLOR_FROZEN, C.COLOR_DENSE,
                                                                                                         C.COLOR_FROZEN, C.COLOR_SPARSE]))
    _layout(fig, "", f"Zahl der Netze (von {nets})", height=330, yrange=(0, nets * 1.12))
    fig.update_xaxes(tickangle=-25)
    return fig


def energy_figure(trace: list[int], n: int) -> go.Figure:
    """Verdoppelte Energie 2E nach jeder Einzelaktualisierung eines Netzes; senkrechte Striche trennen die Durchläufe."""
    fig = go.Figure(go.Scatter(x=list(range(len(trace))), y=trace, mode="lines+markers", line=dict(color=C.COLOR_LINE, shape="hv"), name="2E",
                               hovertemplate="Einzelaktualisierung %{x}: 2E = %{y}<extra></extra>"))
    for k in range(n, len(trace), n):
        fig.add_vline(x=k, line=dict(color="rgba(128,128,128,0.4)", dash="dot"))
    return _layout(fig, f"Einzelaktualisierungen (Durchlauf = {n})", "2E(x) = −xᵀWx + 2θᵀx", height=300)


def glider_figure(times: list[int], shares: list[float], alpha: float, runs: int) -> go.Figure:
    """Anteil der Läufe mit Gleiter (Messung, Fehlerbalken) neben der Untergrenze α^(4t)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=shares, mode="lines+markers", name="gemessen", line=dict(color=C.COLOR_DENSE),
                             error_y=dict(type="data", array=[binom_se(s, runs) for s in shares], visible=True, thickness=1)))
    fig.add_trace(go.Scatter(x=times, y=[glider_approx(alpha, t) for t in times], mode="lines", name="Untergrenze α^(4t) (ohne Rauschen)",
                             line=dict(color=C.COLOR_FROZEN, dash="dash")))
    return _layout(fig, "Zeit (Schritte)", "Anteil der Läufe mit Gleiter", height=320, yrange=(-0.05, 1.08))


def pair_figure(table: dict) -> go.Figure:
    """Kleinstes t2 je t1 (aus pair_table); ohne Erfolg bis N + 1 steht der Balken nicht."""
    ts = sorted(table)
    ok = [(t, table[t]) for t in ts if table[t] is not None]
    fig = go.Figure(go.Bar(x=[t for t, _ in ok], y=[v for _, v in ok], marker_color=C.COLOR_DENSE, text=[str(v) for _, v in ok], textposition="outside"))
    top = max([v for _, v in ok] + [1])
    return _layout(fig, "t1 (Schritte Regel 184)", "kleinstes t2 (Schritte Regel 232), das alle Zustände klassifiziert", height=300, yrange=(0, top * 1.25))
