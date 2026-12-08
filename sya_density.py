"""Dichteklassifikation auf dem Ring: ein Zellularautomat soll herausfinden, ob mehr als die Hälfte der Zellen 1 ist.

Aufgabe (N ungerade): Ziel ist 'alles 1', wenn mehr als N/2 Zellen 1 sind, sonst 'alles 0'.
* streng (die Aufgabe): der Zustand zur Zeit 2N ist das Ziel und bleibt es bis zur Zeit 3N;
* großzügig: das Ziel wird zu irgendeinem Zeitpunkt bis 2N durchlaufen.
Regel 184 (Verkehr; erhält die Zahl der Einsen) und Regel 232 (Mehrheit aus drei Zellen) aus der Wolfram-Nummer; GKL (Gacs, Kurdyumov, Levin) mit Radius 3.
Zustände sind Ganzzahlen (Bit i = Zelle i), N <= 31."""

import numpy as np

from sya_stream import Streams


def eca_next(x: np.ndarray, rule: int, n: int) -> np.ndarray:
    """Ein Schritt der elementaren Regel `rule` (Wolfram-Nummer) auf Zuständen als Ganzzahlen (Bit i = Zelle i, Ring mit n Zellen)."""
    mask = (1 << n) - 1
    left = ((x << 1) | (x >> (n - 1))) & mask  # Bit i = Zelle i-1
    right = ((x >> 1) | ((x & 1) << (n - 1))) & mask  # Bit i = Zelle i+1
    out = np.zeros_like(x)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                if (rule >> (4 * a + 2 * b + c)) & 1:
                    out |= (left if a else ~left) & (x if b else ~x) & (right if c else ~right)
    return out & mask


def all_states(n: int) -> np.ndarray:
    return np.arange(1 << n, dtype=np.int64)


def targets(n: int) -> np.ndarray:
    """Zielzustand zu jedem der 2^n Zustände (alles 1 bei mehr als n/2 Einsen, sonst alles 0)."""
    s = all_states(n)
    ones = np.zeros(len(s), dtype=np.int64)
    for b in range(n):
        ones += (s >> b) & 1
    return np.where(2 * ones > n, (1 << n) - 1, 0).astype(np.int64)


def pair_table(n: int) -> dict:
    """Regel 184 für t1 Schritte, dann Regel 232 für t2 Schritte: zu jedem t1 = 0..n das kleinste t2 = 0..n+1, bei dem ALLE 2^n Zustände
    genau im Ziel liegen (None: keines bis n + 1)."""
    tgt = targets(n)
    x1 = all_states(n)
    table = {}
    for t1 in range(n + 1):
        y = x1.copy()
        first = None
        for t2 in range(n + 2):
            if (y == tgt).all():
                first = t2
                break
            y = eca_next(y, 232, n)
        table[t1] = first
        x1 = eca_next(x1, 184, n)
    return table


def pair_correct(n: int, t1: int, t2: int) -> int:
    """Zahl der Zustände unter allen 2^n, die nach t1 Schritten Regel 184 und t2 Schritten Regel 232 genau im Ziel sind."""
    tgt = targets(n)
    y = all_states(n)
    for _ in range(t1):
        y = eca_next(y, 184, n)
    for _ in range(t2):
        y = eca_next(y, 232, n)
    return int((y == tgt).sum())


def smallest_pair(table: dict) -> tuple[int, int] | None:
    """Kleinstes t1 mit Erfolg, dazu das kleinste t2 (aus pair_table)."""
    for t1 in sorted(table):
        if table[t1] is not None:
            return t1, table[t1]
    return None


def single_rules(n: int) -> dict:
    """Alle 256 elementaren Regeln einzeln, alle 2^n Zustände. Gezählt wird je Regel die Zahl der Zustände, die
    * großzügig (Ziel zu irgendeinem Zeitpunkt 0..2n durchlaufen) und
    * streng (Zustand zur Zeit 2n gleich Ziel und bleibt es bis 3n)
    ihr Ziel erreichen. Rückgabe: Listen der Regeln, die alle 2^n Zustände lösen, und die besten Trefferzahlen mit ihren Regeln."""
    tgt = targets(n)
    states = all_states(n)
    gen, strict = [], []
    for rule in range(256):
        succ = eca_next(states, rule, n)
        y = states.copy()
        hit = y == tgt
        stay = np.ones(len(states), dtype=bool)
        for t in range(1, 3 * n + 1):
            y = succ[y]
            if t <= 2 * n:
                hit |= y == tgt
            if t >= 2 * n:
                stay &= y == tgt
        gen.append(int(hit.sum()))
        strict.append(int(stay.sum()))
    total = 1 << n

    def best(counts):
        top = max(counts)
        return {"best": top, "rules": [r for r, c in enumerate(counts) if c == top]}

    return {
        "n": n, "states": total,
        "generous_solving": [r for r, c in enumerate(gen) if c == total], "strict_solving": [r for r, c in enumerate(strict) if c == total],
        "generous": best(gen), "strict": best(strict), "generous_counts": gen, "strict_counts": strict,
    }


def gkl_step(y: np.ndarray) -> np.ndarray:
    """GKL-Regel (Radius 3) auf 0/1-Feldern (Läufe, N): Zelle 0 -> Mehrheit aus Zelle, linkem Nachbarn und drittem linken; Zelle 1 -> Zelle, rechter und dritter rechter."""
    y16 = y.astype(np.int16)
    m0 = (y16 + np.roll(y, 1, 1) + np.roll(y, 3, 1)) >= 2
    m1 = (y16 + np.roll(y, -1, 1) + np.roll(y, -3, 1)) >= 2
    return np.where(y == 1, m1, m0).astype(np.uint8)


def majority_step(y: np.ndarray) -> np.ndarray:
    return ((np.roll(y, 1, 1).astype(np.int16) + y + np.roll(y, -1, 1)) >= 2).astype(np.uint8)


def rule184_step(y: np.ndarray) -> np.ndarray:
    return ((np.roll(y, 1, 1) & (1 - y)) | (y & np.roll(y, -1, 1))).astype(np.uint8)


def sample_starts(streams: Streams, n: int, kind: str) -> np.ndarray:
    """Startzustände (Läufe, n): 'bernoulli' jede Zelle mit ½; 'knapp' genau (n+1)/2 Einsen in der einen Hälfte der Läufe und (n-1)/2 in der anderen."""
    if kind == "bernoulli":
        return streams.below_threshold(n, 0.5).astype(np.uint8)
    x = streams.choose_exact(n, (n + 1) // 2)
    half = streams.runs // 2
    x[half:] = 1 - x[half:]
    return x


def classify_sample(streams: Streams, n: int, kind: str, method: str, eps: float, t1: int | None = None, t2: int | None = None) -> float:
    """Erfolgsanteil über die Läufe von `streams`: der Endzustand ist genau das Ziel.
    method 'pair' (t1 Schritte Regel 184, dann t2 Schritte Regel 232, Standard ((n-1)/2, (n+1)/2)) oder 'gkl' (2n Schritte).
    Rauschen eps: nach jedem Schritt kippt jede Zelle, außer nach dem letzten."""
    x = sample_starts(streams, n, kind)
    ones = x.sum(axis=1)
    target = ((2 * ones > n).astype(np.uint8))[:, None] * np.ones((1, n), dtype=np.uint8)
    if method == "pair":
        h = (n - 1) // 2
        t1 = h if t1 is None else t1
        t2 = h + 1 if t2 is None else t2
        steps = [rule184_step] * t1 + [majority_step] * t2
    elif method == "gkl":
        steps = [gkl_step] * (2 * n)
    else:
        raise ValueError(method)
    y = x
    for k, f in enumerate(steps):
        y = f(y)
        if eps > 0 and k < len(steps) - 1:
            y = y ^ streams.below_threshold(n, eps).astype(np.uint8)
    return float((y == target).all(axis=1).mean())


def zell_alpha_count(n: int) -> tuple[int, int]:
    """Regel 184 unter Zell-α: für jedes Paar aus Zustand und Auswahl der aktualisierten Zellen (beide über alle 2^n Möglichkeiten) wird nur die Auswahl
    aktualisiert, die Nachbarn zählen mit ihren alten Werten. Rückgabe: (Paare, bei denen sich die Zahl der Einsen ändert, Zahl aller Paare)."""
    states = all_states(n)
    new = eca_next(states, 184, n)
    changed = 0
    for sel in range(1 << n):
        y = (new & sel) | (states & ~sel & ((1 << n) - 1))
        ones_old = np.zeros(len(states), dtype=np.int64)
        ones_new = np.zeros(len(states), dtype=np.int64)
        for b in range(n):
            ones_old += (states >> b) & 1
            ones_new += (y >> b) & 1
        changed += int((ones_old != ones_new).sum())
    return changed, (1 << n) * (1 << n)
