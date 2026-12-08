"""Symmetrische Schwellennetze und der Satz von Goles: parallel (alle Knoten gleichzeitig) und sequentiell (Knoten für Knoten).

Modell: n Knoten, symmetrische ganzzahlige Gewichte W (außerhalb der Diagonale -1, 0, 1), Schwellen theta in {-1, 0, 1}, Zustand x in {0,1}^n,
Feld s_i = sum_j W_ij x_j - theta_i.
* Regel A: neu 1 bei s >= 0, sonst 0 (Gleichstand ergibt 1).
* Regel B: neu 1 bei s > 0, 0 bei s < 0, bei s = 0 bleibt der Zustand.
* Energie (verdoppelt, ganzzahlig): 2E(x) = -x^T W x + 2 theta^T x. Eine Einzelaktualisierung von Knoten i ändert 2E um -2 d s_i - W_ii d^2 (d = neu - alt).
Der Satz (Stufe S der Quellenlage, am Original zu prüfen) sagt: parallel endet jede Bahn in einem Fixpunkt oder einem Zweierzyklus;
sequentiell endet sie bei nichtnegativer Diagonale in einem Fixpunkt. Hier wird das gezählt, nicht vorausgesetzt."""

import itertools

import numpy as np

import sya_constants as C
from sya_stream import Streams


def make_nets(streams: Streams, n: int, dens: float, diag: str) -> tuple[np.ndarray, np.ndarray]:
    """Ein Zufallsnetz je Lauf: Kante mit Wahrscheinlichkeit dens (Gewicht -1 oder +1 gleich wahrscheinlich), symmetrisch; Schwellen gleichverteilt in -1, 0, 1.
    diag: 'zero' (alle 0), 'nonneg' (je Knoten 0 oder +1), 'neg' (je Knoten 0 oder -1), 'allneg' (alle -1)."""
    runs = streams.runs
    iu = np.triu_indices(n, 1)
    m = len(iu[0])
    present = streams.below_threshold(m, dens)
    sign = streams.integers(m, 2) * 2 - 1
    vals = (present * sign).astype(np.int32)
    w = np.zeros((runs, n, n), dtype=np.int32)
    w[:, iu[0], iu[1]] = vals
    w[:, iu[1], iu[0]] = vals
    idx = np.arange(n)
    if diag == "nonneg":
        d = streams.integers(n, 2)
    elif diag == "neg":
        d = -streams.integers(n, 2)
    elif diag == "allneg":
        d = -np.ones((runs, n), dtype=np.int64)
    elif diag == "zero":
        d = np.zeros((runs, n), dtype=np.int64)
    else:
        raise ValueError(diag)
    w[:, idx, idx] = d
    theta = (streams.integers(n, 3) - 1).astype(np.int32)
    return w, theta


def update(s: np.ndarray, x: np.ndarray, rule: str) -> np.ndarray:
    """Neuer Zustand aus dem Feld s und dem alten Zustand x nach Regel 'A' oder 'B'."""
    if rule == "A":
        return (s >= 0).astype(np.int32)
    if rule == "B":
        return np.where(s > 0, 1, np.where(s < 0, 0, x)).astype(np.int32)
    raise ValueError(rule)


def parallel_periods(w: np.ndarray, theta: np.ndarray, x0: np.ndarray, rule: str, burn: int, kmax: int = 8) -> np.ndarray:
    """Periode des Zyklus, in den jedes Netz nach `burn` Schritten gelaufen ist (1 = Fixpunkt); 0 = in kmax Schritten nicht zurückgekehrt."""
    x = x0.copy()
    s = np.einsum("bij,bj->bi", w, x) - theta
    for _ in range(burn):
        x = update(s, x, rule)
        s = np.einsum("bij,bj->bi", w, x) - theta
    s0 = x.copy()
    period = np.zeros(len(x), dtype=np.int64)
    for k in range(1, kmax + 1):
        x = update(s, x, rule)
        s = np.einsum("bij,bj->bi", w, x) - theta
        period[(x == s0).all(axis=1) & (period == 0)] = k
    return period


def sequential(w: np.ndarray, theta: np.ndarray, x0: np.ndarray, rule: str, sweeps: int, streams: Streams | None):
    """Knoten für Knoten, sofort wirksam; streams=None: feste Reihenfolge 0..n-1, sonst je Durchlauf eine zufällige Reihenfolge je Netz.
    Rückgabe: (Durchlaufzahl bis zum ersten Durchlauf ohne Änderung, -1 falls keiner; Energie bei mindestens einer Einzelaktualisierung gestiegen?)."""
    b, n = x0.shape
    x = x0.copy()
    ar = np.arange(b)
    conv = np.full(b, -1)
    increased = np.zeros(b, dtype=bool)
    diag = np.einsum("bii->bi", w)
    for sw in range(1, sweeps + 1):
        order = np.tile(np.arange(n), (b, 1)) if streams is None else streams.permutations(n)
        changed = np.zeros(b, dtype=bool)
        for k in range(n):
            i = order[:, k]
            s = (w[ar, i, :] * x).sum(axis=1) - theta[ar, i]
            cur = x[ar, i]
            new = update(s, cur, rule)
            d = new - cur
            increased |= (-2 * d * s - diag[ar, i] * d * d) > 0
            x[ar, i] = new
            changed |= d != 0
        conv[(~changed) & (conv < 0)] = sw
    return conv, increased


def energy2(w: np.ndarray, theta: np.ndarray, x: np.ndarray) -> int:
    """Verdoppelte Energie 2E(x) = -x^T W x + 2 theta^T x eines Netzes (w: (n,n), theta: (n,), x: (n,))."""
    return int(-(x @ w @ x) + 2 * (theta @ x))


def energy_trace(w: np.ndarray, theta: np.ndarray, x: np.ndarray, rule: str, order_each_sweep, sweeps: int = 6) -> list[int]:
    """2E vor der ersten und nach jeder Einzelaktualisierung eines Netzes (sequentiell); order_each_sweep: Liste von Reihenfolgen, eine je Durchlauf."""
    x = x.copy()
    trace = [energy2(w, theta, x)]
    for sw in range(sweeps):
        for i in order_each_sweep[sw]:
            s = int(w[i] @ x - theta[i])
            x[i] = update(np.array([s]), np.array([x[i]]), rule)[0]
            trace.append(energy2(w, theta, x))
    return trace


def evaluate(n: int, dens: float, diag: str, rule: str, order: str, nets: int, seeds) -> dict:
    """Eine Zeile der Messung: `nets` Zufallsnetze (je ein Strom aus `seeds`), ein zufälliger Startzustand je Netz (Dichte 1/2).
    Parallel: Einlaufzeit 2n² + 4n Schritte, dann Periode (1, 2, größer als 2 oder nicht in 8 Schritten zurückgekehrt).
    Sequentiell (order 'random' oder 'fixed'): Fixpunkt innerhalb von 100 (n <= 20) bzw. 150 Durchläufen, und Energieanstieg."""
    streams = Streams(seeds)
    w, theta = make_nets(streams, n, dens, diag)
    x0 = streams.below_threshold(n, 0.5).astype(np.int32)
    per = parallel_periods(w, theta, x0, rule, burn=2 * n * n + 4 * n)
    sweeps = C.G_SWEEPS_SMALL if n <= 20 else C.G_SWEEPS_LARGE
    conv, inc = sequential(w, theta, x0, rule, sweeps, streams if order == "random" else None)
    return {
        "nets": nets, "n": n, "dens": dens, "diag": diag, "rule": rule, "order": order,
        "p1": int((per == 1).sum()), "p2": int((per == 2).sum()), "longer": int(((per > 2) | (per == 0)).sum()),
        "fixed": int((conv >= 0).sum()), "increased": int(inc.sum()), "max_sweeps": sweeps,
    }


# ------------------------------------------------------------------------------------------------ Aufzählung kleiner Netze

def enumerate_nets(n: int, diag_vals) -> tuple[np.ndarray, np.ndarray]:
    """Alle symmetrischen Netze mit Gewichten -1, 0, 1 außerhalb der Diagonale, Diagonale aus diag_vals (je Knoten frei) und Schwellen -1, 0, 1."""
    pairs = list(itertools.combinations(range(n), 2))
    rows = np.array(list(itertools.product((-1, 0, 1), repeat=len(pairs))), dtype=np.int32)
    dgs = np.array(list(itertools.product(diag_vals, repeat=n)), dtype=np.int32)
    ths = np.array(list(itertools.product((-1, 0, 1), repeat=n)), dtype=np.int32)
    a = np.array(list(itertools.product(range(len(rows)), range(len(dgs)), range(len(ths)))), dtype=np.int64)
    w = np.zeros((len(a), n, n), dtype=np.int32)
    for c, (i, j) in enumerate(pairs):
        w[:, i, j] = rows[a[:, 0], c]
        w[:, j, i] = rows[a[:, 0], c]
    for i in range(n):
        w[:, i, i] = dgs[a[:, 1], i]
    return w, ths[a[:, 2]]


def all_states_check(w: np.ndarray, theta: np.ndarray, rule: str, order) -> tuple[np.ndarray, np.ndarray]:
    """Für jedes Netz und ALLE 2^n Zustände: größte parallele Periode und ob die sequentielle Abbildung (Reihenfolge `order`) nur Fixpunkte hat."""
    k, n, _ = w.shape
    s_count = 1 << n
    x0 = ((np.arange(s_count)[:, None] >> np.arange(n)) & 1).astype(np.int32)
    x = np.broadcast_to(x0, (k, s_count, n)).copy()
    for _ in range(s_count):
        x = update(np.einsum("kij,ksj->ksi", w, x) - theta[:, None, :], x, rule)
    ref = x.copy()
    period = np.zeros((k, s_count), dtype=np.int64)
    for p in range(1, s_count + 1):
        x = update(np.einsum("kij,ksj->ksi", w, x) - theta[:, None, :], x, rule)
        period[(x == ref).all(axis=2) & (period == 0)] = p
    if not (period > 0).all():
        raise ValueError("nach 2^n Schritten liegt nicht jeder Zustand auf einem Zyklus")

    def sweep(y):
        for i in order:
            s = (w[:, i, None, :] * y).sum(axis=2) - theta[:, None, i]
            y[:, :, i] = update(s, y[:, :, i], rule)

    y = np.broadcast_to(x0, (k, s_count, n)).copy()
    for _ in range(s_count + 1):
        sweep(y)
    y2 = y.copy()
    sweep(y2)
    return period.max(axis=1), (y2 == y).all(axis=(1, 2))
