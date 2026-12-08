"""Kleine Tori, alle Zustände aufgezählt: Zustände je Periode des Endzyklus und Fixpunkte unter Zeilenreihenfolge-Aktualisierung.

Zustand = Bitmaske, Zelle i*w+j = Bit i*w+j. Gezählt werden **Zustände** (samt ihren Vorläufern, die in den Zyklus einlaufen), nicht Zyklen.
Zwei Regeln: 'life' (B3/S23, Moore-Nachbarschaft, 8 Nachbarn) und 'majority' (Mehrheit aus der Zelle und ihren 4 Nachbarn: neu 1 bei mindestens 3 von 5;
eine symmetrische Schwellenregel im Sinne von Goles). Kleine Tori sind keine Modelle großer."""

import numpy as np

RULES = ("life", "majority")


def neighbor_table_hw(h: int, w: int, kind: str = "moore") -> np.ndarray:
    """Zellnummern der Nachbarn je Zelle auf dem h x w Torus: 'moore' 8 Nachbarn, 'neumann' 4 Nachbarn (oben, unten, links, rechts)."""
    idx = np.arange(h * w).reshape(h, w)
    if kind == "moore":
        shifts = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
    else:
        shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    return np.stack([np.roll(np.roll(idx, -di, 0), -dj, 1).reshape(-1) for di, dj in shifts], axis=1)


def _new_cells(x: np.ndarray, nb: np.ndarray, rule: str) -> np.ndarray:
    """Neue Zellwerte für Zustände x (Zeilen), alle Zellen gleichzeitig."""
    if rule == "life":
        cnt = x[:, nb].sum(axis=2)
        return ((cnt == 3) | ((cnt == 2) & (x == 1))).astype(np.uint8)
    cnt = x[:, nb].sum(axis=2) + x
    return (cnt >= 3).astype(np.uint8)


def _nb_for(h: int, w: int, rule: str) -> np.ndarray:
    return neighbor_table_hw(h, w, "moore" if rule == "life" else "neumann")


def successors(h: int, w: int, rule: str) -> np.ndarray:
    """Nachfolger jedes der 2^(h*w) Zustände unter synchroner Aktualisierung."""
    nc = h * w
    nb = _nb_for(h, w, rule)
    weights = 1 << np.arange(nc, dtype=np.int64)
    f = np.zeros(1 << nc, dtype=np.int64)
    step = 1 << 16
    for lo in range(0, 1 << nc, step):
        s = np.arange(lo, min(lo + step, 1 << nc), dtype=np.int64)
        x = ((s[:, None] >> np.arange(nc)) & 1).astype(np.uint8)
        f[lo:lo + len(s)] = (_new_cells(x, nb, rule).astype(np.int64) * weights).sum(axis=1)
    return f


def states_per_period(f: np.ndarray, max_period: int = 64) -> dict:
    """Zahl der Zustände (samt Vorläufern) je Periode des Endzyklus: f^512 liegt auf einem Zyklus (das wird geprüft: Einlaufzeit höchstens 512)."""
    g = f
    for _ in range(9):
        g = g[g]
    z = g.copy()
    per = np.zeros(len(f), dtype=np.int64)
    for k in range(1, max_period + 1):
        z = f[z]
        per[(z == g) & (per == 0)] = k
    if not (per > 0).all():
        raise ValueError("ein Zustand liegt nach 512 Schritten auf keinem Zyklus der Länge <= max_period")
    return {int(p): int((per == p).sum()) for p in np.unique(per)}


def periods(h: int, w: int, rule: str) -> dict:
    return states_per_period(successors(h, w, rule))


def fixed_order_fixpoints(h: int, w: int, rule: str, sweeps: int = 60) -> int:
    """Zahl der Zustände, die unter Zeilenreihenfolge-Aktualisierung (Zelle für Zelle, sofort wirksam) nach höchstens `sweeps` Durchläufen ein Fixpunkt sind
    (ein Durchlauf ohne Änderung)."""
    nc = h * w
    nb = _nb_for(h, w, rule)
    s = np.arange(1 << nc, dtype=np.int64)
    z = ((s[:, None] >> np.arange(nc)) & 1).astype(np.uint8)
    done = np.zeros(len(z), dtype=bool)
    for _ in range(sweeps):
        changed = np.zeros(len(z), dtype=bool)
        for c in range(nc):
            new = _cell_new(z, nb[c], c, rule)
            changed |= new != z[:, c]
            z[:, c] = new
        done |= ~changed
    return int(done.sum())


def _cell_new(z: np.ndarray, nbc: np.ndarray, c: int, rule: str) -> np.ndarray:
    tot = z[:, nbc].sum(axis=1)
    if rule == "life":
        return ((tot == 3) | ((tot == 2) & (z[:, c] == 1))).astype(np.uint8)
    return ((tot + z[:, c]) >= 3).astype(np.uint8)
