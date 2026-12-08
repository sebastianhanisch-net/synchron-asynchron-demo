"""Zufallsströme je Lauf: SplitMix64 (Kopie in sya_rng.py), für numpy vektorisiert.

SplitMix64 ist zählerbasiert: der j-te Wert (j = 1, 2, ...) eines Stroms mit dem Zufalls-Seed s ist `mix(s + j * GAMMA)` mit Rechnung modulo 2^64.
Das erlaubt es, die Werte vieler Läufe und vieler Zellen in einem Aufruf zu ziehen und dennoch Wert für Wert dasselbe zu liefern wie die Klasse
`SplitMix64.next_u64` in sya_rng.py (tests/test_stream.py prüft das). Jeder Lauf hat seinen eigenen Strom; was ein Lauf zieht, hängt nicht davon ab,
wie viele andere Läufe mitrechnen oder ob sie schon eingefroren und aus der Rechnung genommen sind.

Die Umwandlung in eine Gleitkommazahl (`(u >> 11) / 2^53`) und der Vergleich mit einer Wahrscheinlichkeit sind reine Ganzzahl-Rechnung bis auf
eine exakte Division durch eine Zweierpotenz: auf jeder Plattform dieselben Bits."""

import math

import numpy as np

from sya_rng import SplitMix64

MASK = (1 << 64) - 1
_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
TWO53 = 1 << 53


def run_seeds(master_seed: int, runs: int) -> list[int]:
    """Die Zufalls-Seeds der Läufe: die ersten `runs` Ausgaben eines SplitMix64 mit dem Zufalls-Seed der Messung (Lauf r bekommt immer denselben Zufalls-Seed)."""
    g = SplitMix64(master_seed)
    return [g.next_u64() for _ in range(runs)]


def threshold(p: float) -> int:
    """Ganzzahlschwelle t mit `(u >> 11) < t` genau dann, wenn `(u >> 11) / 2^53 < p` (p ist ein double, p * 2^53 ist exakt)."""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return TWO53
    return math.ceil(p * TWO53)


class Streams:
    """Ein SplitMix64-Strom je Lauf. `u64(k)` liefert die nächsten k Werte jedes Laufs als Feld (Läufe, k); alle Läufe ziehen gleich viele."""

    def __init__(self, seeds):
        self.seeds = np.array([int(s) & MASK for s in seeds], dtype=np.uint64)
        self.pos = 0  # so viele Werte hat jeder Lauf schon gezogen

    @property
    def runs(self) -> int:
        return int(self.seeds.shape[0])

    def keep(self, mask) -> None:
        """Nur die Läufe mit `mask` behalten (z. B. nach dem Einfrieren); die Ströme der übrigen bleiben unberührt."""
        self.seeds = self.seeds[np.asarray(mask)]

    def u64(self, k: int) -> np.ndarray:
        ks = np.arange(self.pos + 1, self.pos + k + 1, dtype=np.uint64) * _GAMMA
        z = self.seeds[:, None] + ks[None, :]
        z ^= z >> _S30
        z *= _M1
        z ^= z >> _S27
        z *= _M2
        z ^= z >> _S31
        self.pos += k
        return z

    def bits53(self, k: int) -> np.ndarray:
        """Die oberen 53 Bit als int64 (Läufe, k): `random() * 2^53`."""
        return (self.u64(k) >> _S11).astype(np.int64)

    def random(self, k: int) -> np.ndarray:
        return self.bits53(k) / float(TWO53)

    def below_threshold(self, k: int, p: float) -> np.ndarray:
        """Wahrheitswerte (Läufe, k): jeder mit der Wahrscheinlichkeit p wahr (gleich `random() < p`)."""
        return self.bits53(k) < threshold(p)

    def integers(self, k: int, n: int) -> np.ndarray:
        """Ganzzahlen 0..n-1 (Läufe, k), wie `SplitMix64.below`: Rest der Division des 64-Bit-Wertes durch n."""
        return (self.u64(k) % np.uint64(n)).astype(np.int64)

    def permutations(self, m: int) -> np.ndarray:
        """Eine Permutation von 0..m-1 je Lauf (Läufe, m): Sortierung nach m gezogenen Schlüsseln (Gleichstände fallen nach dem Index)."""
        return np.argsort(self.bits53(m), axis=1, kind="stable")

    def choose_exact(self, m: int, ones: int) -> np.ndarray:
        """Je Lauf ein Zustand mit genau `ones` Einsen unter m Zellen (0/1-Feld (Läufe, m)): die `ones` Zellen mit den kleinsten Schlüsseln."""
        order = np.argsort(self.bits53(m), axis=1, kind="stable")
        out = np.zeros((self.runs, m), dtype=np.uint8)
        np.put_along_axis(out, order[:, :ones], 1, axis=1)
        return out
