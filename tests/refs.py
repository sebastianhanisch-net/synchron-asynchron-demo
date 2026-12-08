"""Unabhängige Vergleichsfassungen für die Orakel-Tests: reine Python-Schleifen, Mengen, Tupel und Wörterbücher, kein numpy im Rechenweg.

Sie rechnen jede Regel aus ihrer Definition (Nachbarn zählen, Wolfram-Nummer, Schwellenfeld), nicht mit den Funktionen der Demo. Die Fassungen sind an den
Handbeispielen des Plans (Life von Hand, Goles-Netze, Dichteklassifikation) geprüft."""

import itertools


# ------------------------------------------------------------------------------------------------ Life
def life_loop(cells, h, w):
    """Ein synchroner Life-Schritt auf dem h x w Torus; cells = Menge von (Zeile, Spalte). Zählt die Nachbarn je Verschiebung (di, dj)."""
    out = set()
    for i in range(h):
        for j in range(w):
            n = 0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if (di, dj) != (0, 0) and ((i + di) % h, (j + dj) % w) in cells:
                        n += 1
            alive = (i, j) in cells
            if n == 3 or (n == 2 and alive):
                out.add((i, j))
    return out


def to_cells(grid):
    return {(i, j) for i, row in enumerate(grid) for j, v in enumerate(row) if v}


def to_grid(cells, h, w):
    return [[1 if (i, j) in cells else 0 for j in range(w)] for i in range(h)]


def life_sequential(cells, h, w, order):
    """Ein Durchlauf in der Reihenfolge `order` (Liste von (i, j)); jede Änderung wirkt sofort."""
    cur = set(cells)
    for (i, j) in order:
        n = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if (di, dj) != (0, 0) and ((i + di) % h, (j + dj) % w) in cur:
                    n += 1
        if n == 3 or (n == 2 and (i, j) in cur):
            cur.add((i, j))
        else:
            cur.discard((i, j))
    return cur


def pattern(rows, di=0, dj=0):
    return {(i + di, j + dj) for i, r in enumerate(rows) for j, ch in enumerate(r) if ch == "O"}


def min_period(cells, h, w, kmax):
    cur = set(cells)
    for k in range(1, kmax + 1):
        cur = life_loop(cur, h, w)
        if cur == set(cells):
            return k
    return None


# ------------------------------------------------------------------------------------------------ Goles
def nets_all(n, diag_vals, theta_vals=(-1, 0, 1), w_vals=(-1, 0, 1)):
    pairs = list(itertools.combinations(range(n), 2))
    for off in itertools.product(w_vals, repeat=len(pairs)):
        for dg in itertools.product(diag_vals, repeat=n):
            w = [[0] * n for _ in range(n)]
            for (i, j), v in zip(pairs, off):
                w[i][j] = w[j][i] = v
            for i in range(n):
                w[i][i] = dg[i]
            for th in itertools.product(theta_vals, repeat=n):
                yield w, th


def cell_new(w, th, x, i, rule):
    s = sum(w[i][j] * x[j] for j in range(len(x))) - th[i]
    if rule == "A":
        return 1 if s >= 0 else 0
    return 1 if s > 0 else (0 if s < 0 else x[i])


def par_step(w, th, x, rule):
    return tuple(cell_new(w, th, x, i, rule) for i in range(len(x)))


def seq_sweep(w, th, x, rule, order):
    x = list(x)
    for i in order:
        x[i] = cell_new(w, th, x, i, rule)
    return tuple(x)


def cycle_len(step, x):
    """Länge des Zyklus, in den x läuft (der Zustandsraum ist endlich: die erste Wiederholung suchen)."""
    seen = {}
    t = 0
    while x not in seen:
        seen[x] = t
        x = step(x)
        t += 1
    return t - seen[x]


def energie2(w, th, x):
    n = len(x)
    return -sum(w[i][j] * x[i] * x[j] for i in range(n) for j in range(n)) + 2 * sum(th[i] * x[i] for i in range(n))


# ------------------------------------------------------------------------------------------------ Dichteklassifikation
def eca_list(x, rule):
    n = len(x)
    return tuple((rule >> (4 * x[(i - 1) % n] + 2 * x[i] + x[(i + 1) % n])) & 1 for i in range(n))


def tupel_zu_int(t):
    return sum(b << i for i, b in enumerate(t))


def int_zu_tupel(v, n):
    return tuple((v >> i) & 1 for i in range(n))


def tabelle_listen(n):
    """Kleinstes t2 je t1 (None, wenn keines <= n+1), nur mit Listen und der Wolfram-Nummer."""
    zustaende = list(itertools.product((0, 1), repeat=n))
    traj = []
    for x in zustaende:
        tr = [x]
        for _ in range(n):
            tr.append(eca_list(tr[-1], 184))
        traj.append(tr)
    tab = {}
    for t1 in range(n + 1):
        first = None
        ys = [tr[t1] for tr in traj]
        for t2 in range(n + 2):
            if all(y == tuple([1 if 2 * sum(x) > n else 0] * n) for x, y in zip(zustaende, ys)):
                first = t2
                break
            ys = [eca_list(y, 232) for y in ys]
        tab[t1] = first
    return tab


def gkl_list(x):
    n = len(x)
    out = []
    for i in range(n):
        if x[i] == 0:
            trio = x[i] + x[(i - 1) % n] + x[(i - 3) % n]
        else:
            trio = x[i] + x[(i + 1) % n] + x[(i + 3) % n]
        out.append(1 if trio >= 2 else 0)
    return tuple(out)


def regel_kriterien(rule, n):
    """(Treffer großzügig, Treffer streng) einer Regel über alle 2^n Zustände, mit Tupeln: großzügig = Ziel irgendwann bis 2n durchlaufen,
    streng = Zustand zur Zeit 2n gleich Ziel und bleibt es bis 3n."""
    treffer = streng = 0
    for x in itertools.product((0, 1), repeat=n):
        ziel = tuple([1 if 2 * sum(x) > n else 0] * n)
        y = x
        hit = y == ziel
        bleibt = True
        for t in range(1, 3 * n + 1):
            y = eca_list(y, rule)
            if t <= 2 * n:
                hit = hit or y == ziel
            if t >= 2 * n and y != ziel:
                bleibt = False
        treffer += hit
        streng += bleibt
    return treffer, streng


# ------------------------------------------------------------------------------------------------ kleine Tori
def torus_nachfolger_schleife(h, w):
    """Nachfolgerliste aller 2^(h w) Zustände nur über life_loop (Bitmaske, Zelle i*w+j = Bit i*w+j)."""
    nc = h * w
    f = []
    for k in range(1 << nc):
        cells = {(c // w, c % w) for c in range(nc) if (k >> c) & 1}
        nxt = life_loop(cells, h, w)
        f.append(sum(1 << (i * w + j) for (i, j) in nxt))
    return f


def perioden_pfad(f):
    """Zustände je Periode des Endzyklus nur mit Pfadverfolgung und Wörterbuch."""
    n = len(f)
    per = [0] * n
    for s in range(n):
        if per[s]:
            continue
        pfad = {}
        x = s
        t = 0
        while x not in pfad and not per[x]:
            pfad[x] = t
            x = f[x]
            t += 1
        p = per[x] if per[x] else t - pfad[x]
        for y in pfad:
            per[y] = p
    zaehl = {}
    for p in per:
        zaehl[p] = zaehl.get(p, 0) + 1
    return dict(sorted(zaehl.items()))
