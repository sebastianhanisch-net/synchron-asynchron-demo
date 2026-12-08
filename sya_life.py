"""Life (B3/S23) auf dem Torus unter verschiedenen Uhren: synchron, alpha-asynchron, zufällig und fest sequentiell, dazu Rauschen.

Jede Einheit ist eine eigene Funktion ohne versteckten Zustand; Zufall kommt nur über `sya_stream.Streams` (SplitMix64, ein Strom je Lauf).

Begriffe (die Zeit steht in Schritten, nie ohne Nennung der Einheit vergleichen):
* synchron: alle Zellen gleichzeitig; ein Schritt = eine Generation.
* alpha-asynchron: je Schritt aktualisiert jede Zelle unabhängig mit Wahrscheinlichkeit alpha, die Nachbarn zählen mit ihren alten Werten
  (ein Schritt aktualisiert im Mittel alpha * N^2 Zellen; alpha = 1 ist synchron).
* zufällig sequentiell: je Durchlauf wird jede Zelle genau einmal aktualisiert, in zufälliger Reihenfolge, jede Änderung wirkt sofort
  (ein Durchlauf = N^2 Einzelaktualisierungen).
* fest sequentiell: wie zuvor, aber in Zeilenreihenfolge.
* Rauschen epsilon: nach jedem Schritt kippt jede Zelle unabhängig mit Wahrscheinlichkeit epsilon.
* eingefroren: Fixpunkt der synchronen Regel; er ist für jede der asynchronen Fassungen absorbierend. Geprüft wird alle `check_every` Schritte,
  die Einfrierzeit ist also auf diese Schrittweite genau."""

from dataclasses import dataclass, field

import numpy as np

import sya_constants as C
from sya_stream import Streams, run_seeds, threshold

SCHEMES = ("synchron", "alpha", "zufaellig", "fest")


def neighbor_table(n: int) -> np.ndarray:
    """(n*n, 8): die Zellnummern (Zeile * n + Spalte) der acht Moore-Nachbarn je Zelle auf dem n x n Torus (n >= 3, sonst überlappen sie)."""
    idx = np.arange(n * n).reshape(n, n)
    shifts = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
    return np.stack([np.roll(np.roll(idx, -di, 0), -dj, 1).reshape(-1) for di, dj in shifts], axis=1)


def life_step(g: np.ndarray) -> np.ndarray:
    """Ein synchroner Life-Schritt auf dem Torus; g: (..., N, N) mit Werten 0/1 (uint8), die letzten beiden Achsen sind das Gitter."""
    h = np.roll(g, 1, -1) + g + np.roll(g, -1, -1)
    n = np.roll(h, 1, -2) + h + np.roll(h, -1, -2) - g
    return ((n == 3) | ((n == 2) & (g == 1))).astype(np.uint8)


def is_frozen(g: np.ndarray) -> np.ndarray:
    """Je Lauf (Achse 0): ist das Gitter ein Fixpunkt der synchronen Regel?"""
    return (life_step(g) == g).reshape(g.shape[0], -1).all(axis=1)


def random_start(streams: Streams, n: int, p: float) -> np.ndarray:
    """Zufallsstart (Läufe, n, n): jede Zelle lebt mit Wahrscheinlichkeit p (die ersten n*n Werte jedes Stroms)."""
    return streams.below_threshold(n * n, p).reshape(streams.runs, n, n).astype(np.uint8)


def apply_update_mask(g: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Die Zellen in `mask` bekommen ihren neuen Wert (berechnet aus dem alten Gitter), alle übrigen behalten den alten."""
    return np.where(mask, life_step(g), g)


def advance(g: np.ndarray, streams: Streams, alpha: float, eps: float = 0.0) -> np.ndarray:
    """Ein alpha-asynchroner Schritt mit anschließendem Rauschen. alpha >= 1 zieht keine Zufallszahlen (synchron), eps <= 0 ebenso."""
    if alpha < 1.0:
        g = apply_update_mask(g, streams.below_threshold(g.shape[1] * g.shape[2], alpha).reshape(g.shape))
    else:
        g = life_step(g)
    if eps > 0.0:
        g = g ^ streams.below_threshold(g.shape[1] * g.shape[2], eps).reshape(g.shape).astype(np.uint8)
    return g


def sweep_sequential(grid: np.ndarray, nbr: np.ndarray, order: np.ndarray | None) -> None:
    """Ein Durchlauf, jede Zelle einmal, sofort wirksam (in place). grid: (Läufe, n*n); order: (Läufe, n*n) Reihenfolge je Lauf oder None für Zeilenreihenfolge."""
    runs, m = grid.shape
    if order is None:
        for k in range(m):
            tot = grid[:, nbr[k]].sum(axis=1)
            cur = grid[:, k]
            grid[:, k] = (tot == 3) | ((tot == 2) & (cur == 1))
        return
    ar = np.arange(runs)
    for k in range(m):
        cells = order[:, k]
        tot = grid[ar[:, None], nbr[cells]].sum(axis=1)
        cur = grid[ar, cells]
        grid[ar, cells] = (tot == 3) | ((tot == 2) & (cur == 1))


@dataclass
class RunResult:
    """Ergebnis einer Messung mit mehreren Läufen (Achse 0 = Lauf)."""

    scheme: str
    n: int
    steps_done: int  # so viele Schritte (bzw. Durchläufe) wurden gerechnet
    frozen_t: np.ndarray  # Zeit des Einfrierens (Vielfache von check_every), -1 = nicht eingefroren
    start: np.ndarray  # (Läufe, n, n) Startzustand
    final: np.ndarray  # (Läufe, n, n) Zustand am Ende bzw. beim Einfrieren
    density: np.ndarray | None = None  # (Läufe, steps_done + 1) Dichte nach jedem Schritt (nach dem Einfrieren konstant), nur mit record
    dens_at: dict = field(default_factory=dict)  # Prüfzeit -> (Läufe,) Dichte zu dieser Zeit (eingefrorene: Dichte beim Einfrieren)

    def frozen_by(self, t: int) -> np.ndarray:
        return (self.frozen_t >= 0) & (self.frozen_t <= t)


def _simulate_chunk(scheme, n, seeds, steps, p, alpha, eps, checks, check_every, record):
    streams = Streams(seeds)
    runs = streams.runs
    g = random_start(streams, n, p)
    start = g.copy()
    ids = np.arange(runs)
    frozen_t = np.full(runs, -1, dtype=np.int64)
    final = np.zeros_like(g)
    dens_at = {c: np.full(runs, np.nan) for c in checks}
    density = np.zeros((runs, steps + 1)) if record else None
    nbr = neighbor_table(n) if scheme in ("zufaellig", "fest") else None
    if record:
        density[:, 0] = g.reshape(runs, -1).mean(axis=1)
    done = steps
    for t in range(1, steps + 1):
        if scheme == "synchron":
            g = advance(g, streams, 1.0, eps)
        elif scheme == "alpha":
            g = advance(g, streams, alpha, eps)
        else:
            flat = g.reshape(g.shape[0], -1).copy()
            order = streams.permutations(n * n) if scheme == "zufaellig" else None
            sweep_sequential(flat, nbr, order)
            g = flat.reshape(g.shape)
            if eps > 0.0:
                g = g ^ streams.below_threshold(n * n, eps).reshape(g.shape).astype(np.uint8)
        dens_now = g.reshape(g.shape[0], -1).mean(axis=1)
        if record:
            density[ids, t] = dens_now
        if t % check_every == 0:
            fz = is_frozen(g)
            if fz.any():
                fid = ids[fz]
                frozen_t[fid] = t
                final[fid] = g[fz]
                for c in checks:
                    if c >= t:
                        dens_at[c][fid] = dens_now[fz]
                if record:
                    density[fid, t + 1:] = dens_now[fz][:, None]
                keep = ~fz
                ids, g, dens_now = ids[keep], g[keep], dens_now[keep]
                streams.keep(keep)
                if ids.size == 0:
                    done = t
                    break
        if t in dens_at and ids.size:
            dens_at[t][ids] = dens_now
    if ids.size:
        final[ids] = g
    return RunResult(scheme, n, done, frozen_t, start, final, density, dens_at)


def simulate(scheme: str, n: int, seeds, steps: int, p: float = C.DEFAULT_P, alpha: float = 1.0, eps: float = 0.0, checks=(),
             check_every: int = 10, record: bool = False, chunk: int = 25) -> RunResult:
    """Läufe (je ein Zufalls-Seed in `seeds`) unter der Uhr `scheme`; eingefrorene Läufe werden aus der Rechnung genommen.

    Läufe sind voneinander unabhängig (eigener Strom): das Ergebnis eines Laufs hängt weder von `chunk` noch von den anderen Läufen ab."""
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    seeds = list(seeds)
    parts = [_simulate_chunk(scheme, n, seeds[i:i + chunk], steps, p, alpha, eps, tuple(checks), check_every, record)
             for i in range(0, len(seeds), chunk)]
    done = max(r.steps_done for r in parts)
    density = None
    if record:
        density = np.zeros((len(seeds), steps + 1))
        row = 0
        for r in parts:
            density[row:row + r.density.shape[0], :] = r.density
            row += r.density.shape[0]
    return RunResult(
        scheme, n, done,
        np.concatenate([r.frozen_t for r in parts]), np.concatenate([r.start for r in parts]), np.concatenate([r.final for r in parts]),
        density, {c: np.concatenate([r.dens_at[c] for r in parts]) for c in checks},
    )


def classify(result: RunResult, t: int, dense_above: float = C.DENSE_ABOVE) -> dict:
    """Anteile (in Läufen) zur Zeit t: dicht (nicht eingefroren, Dichte über der Schwelle), eingefroren (Einfrierzeit <= t), aktiv-dünn (der Rest)."""
    fr = result.frozen_by(t)
    d = result.dens_at[t]
    runs = len(fr)
    dense = (~fr) & (d > dense_above)
    return {"dicht": float(dense.sum()) / runs, "eingefroren": float(fr.sum()) / runs, "aktiv_duenn": float(((~fr) & (d <= dense_above)).sum()) / runs,
            "runs": runs}


# ------------------------------------------------------------------------------------------------ Gleiter

GLIDER = ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2))  # Zeile, Spalte (nach rechts unten laufend)


def _normalize(cells) -> tuple:
    mi = min(i for i, _ in cells)
    mj = min(j for _, j in cells)
    return tuple(sorted((i - mi, j - mj) for i, j in cells))


def _glider_variants() -> frozenset:
    """Alle Gestalten eines Gleiters: 4 Phasen mal 8 Drehungen und Spiegelungen, auf die obere linke Ecke verschoben."""
    g = np.zeros((10, 10), dtype=np.uint8)
    for i, j in GLIDER:
        g[3 + i, 3 + j] = 1
    out = set()
    for _ in range(4):
        cells = [(int(i), int(j)) for i, j in zip(*np.nonzero(g))]
        for _rot in range(4):
            cells = [(j, -i) for i, j in cells]
            out.add(_normalize(cells))
            out.add(_normalize([(i, -j) for i, j in cells]))
        g = life_step(g)
    return frozenset(out)


GLIDER_VARIANTS = _glider_variants()


def has_glider(grid: np.ndarray) -> bool:
    """Enthält das Gitter (Torus) einen Gleiter? Erkennung: eine 8-zusammenhängende Gruppe lebender Zellen aus genau 5 Zellen, deren Gestalt
    eine Phase des Gleiters in einer der 8 Lagen ist. Ein Gleiter, der eine weitere lebende Zelle berührt, zählt nicht."""
    n = grid.shape[0]
    live = {(int(i), int(j)) for i, j in zip(*np.nonzero(grid))}
    if len(live) < 5:
        return False
    seen = set()
    for start in live:
        if start in seen:
            continue
        comp = {start: (0, 0)}  # Zelle -> Lage ohne Torus-Umbruch
        stack = [start]
        while stack and len(comp) <= 5:  # bei mehr als 5 Zellen ist es kein Gleiter: abbrechen (jede Teilsuche derselben Gruppe bricht ebenso ab)
            ci, cj = stack.pop()
            di0, dj0 = comp[(ci, cj)]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = ((ci + di) % n, (cj + dj) % n)
                    if (di or dj) and nb in live and nb not in comp:
                        comp[nb] = (di0 + di, dj0 + dj)
                        stack.append(nb)
        seen.update(comp)
        if len(comp) == 5 and _normalize(list(comp.values())) in GLIDER_VARIANTS:
            return True
    return False


def glider_start(runs: int, n: int, at: int = 10) -> np.ndarray:
    g = np.zeros((runs, n, n), dtype=np.uint8)
    for i, j in GLIDER:
        g[:, at + i, at + j] = 1
    return g


def glider_survival(n: int, seeds, steps: int, alpha: float, eps: float, every: int = 10) -> tuple[list[int], list[float]]:
    """Anteil der Läufe mit Gleiter zu den Zeiten 0, every, 2*every, ..., steps (ein einzelner Gleiter im sonst leeren n x n Torus)."""
    seeds = list(seeds)
    streams = Streams(seeds)
    g = glider_start(len(seeds), n)
    times, shares = [0], [1.0]
    for t in range(1, steps + 1):
        g = advance(g, streams, alpha, eps)
        if t % every == 0 or t == steps:
            times.append(t)
            shares.append(sum(has_glider(g[i]) for i in range(len(seeds))) / len(seeds))
    return times, shares



__all__ = ["SCHEMES", "advance", "classify", "has_glider", "is_frozen", "life_step", "random_start", "run_seeds", "simulate", "threshold"]
