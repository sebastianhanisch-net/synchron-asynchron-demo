"""Konstanten: Regler-Grenzen, feste Annahmen, Rechenbudgets, Farben und Presets.

Rechenbudget (Live-Rechenzeit höchstens 10 s je Klick, Wanduhr, ein Kern; durchgesetzt als festes Budget an Zahlen, nie an der Uhr):
* alpha-asynchron und synchron:  Läufe * Schritte * N^2 <= BUDGET_CELL_STEPS (Zell-Schritte).
* zufällig sequentiell:          Läufe * Durchläufe * N^2 <= BUDGET_SEQ_UPDATES (Einzelaktualisierungen).
Darüber kürzt die App die Schrittzahl, zeigt die Kürzung an und nennt im Verdikt die tatsächlich gerechnete Zahl. Wie lange das auf Streamlit Cloud
dauert, ist nicht gemessen (Annahme: 3- bis 5-mal langsamer als lokal)."""

# ------------------------------------------------------------------------------------------------ Life, Uhr und Rauschen
DEFAULT_P = 0.30  # Startdichte
DENSE_ABOVE = 0.10  # „dicht“ heißt: nicht eingefroren und Dichte über 0,10 (vorab festgelegt, V1: dünne Zustände 0,02 bis 0,04)
CHECK_EVERY = 10  # Schrittweite der Prüfung auf „eingefroren“
LIVE_RUNS = 10
BUDGET_CELL_STEPS = 100_000_000
BUDGET_SEQ_UPDATES = 1_500_000

SCHEME_LABELS = {"synchron": "synchron", "alpha": "α-asynchron", "zufaellig": "zufällig sequentiell"}
SCHEME_KEYS = {v: k for k, v in SCHEME_LABELS.items()}
SCHEME_OPTIONS = tuple(SCHEME_LABELS.values())

E1_ALPHA_MIN, E1_ALPHA_MAX = 0.70, 1.00
E1_P_MIN, E1_P_MAX = 0.05, 0.60
E1_N_OPTIONS = (24, 32, 40, 48)
E1_STEPS_OPTIONS = (100, 300, 1000, 3000)

# ------------------------------------------------------------------------------------------------ Übergang (eingefrorene Tabelle)
TABLE_N = (64, 128)
TABLE_CHECKS = (250, 500, 1000, 2000, 4000, 8000, 16000)
TABLE_ALPHAS = (0.70, 0.80, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94)
TABLE_RUNS = {64: 200, 128: 60}
TABLE_STEPS = 16000
STATIONARY_TOL = 0.10  # „stationär“ heißt: Anteil dicht ändert sich zwischen t = 8 000 und 16 000 um höchstens 0,10 (vorab festgelegt)
E2_LIVE_ALPHA_MIN, E2_LIVE_ALPHA_MAX = 0.80, 0.96
E2_LIVE_N_OPTIONS = (24, 32, 48)

# ------------------------------------------------------------------------------------------------ Goles
G_N_MIN, G_N_MAX = 4, 30
G_DENS_MIN, G_DENS_MAX = 0.1, 0.9
G_NETS = 200
DIAG_LABELS = {"zero": "0", "nonneg": "0 oder +1 (je Knoten)", "neg": "0 oder −1 (je Knoten)", "allneg": "durchweg −1"}
DIAG_KEYS = {v: k for k, v in DIAG_LABELS.items()}
DIAG_OPTIONS = tuple(DIAG_LABELS.values())
RULE_OPTIONS = ("A: Gleichstand ergibt 1", "B: Gleichstand behält den Zustand")
ORDER_OPTIONS = ("zufällige Reihenfolge", "feste Reihenfolge")
G_SWEEPS_SMALL, G_SWEEPS_LARGE = 100, 150  # Höchstzahl Durchläufe bis zum Fixpunkt (n <= 20 bzw. größer)

# ------------------------------------------------------------------------------------------------ Gleiter
GL_ALPHA_OPTIONS = (0.9, 0.95, 0.99, 0.999, 1.0)
GL_EPS_OPTIONS = (0.0, 1e-5, 1e-4, 1e-3)
GL_RUNS = 100
GL_N = 32
GL_STEPS_MIN, GL_STEPS_MAX = 20, 100

# ------------------------------------------------------------------------------------------------ Dichteklassifikation
D_N_OPTIONS = (7, 9, 11, 13, 15, 17, 19)
D_N_LIVE_TABLE = 15  # bis hierher rechnet die App die exakte Tabelle live (N = 19: 3 s lokal, vorgerechnet)
D_RULES_LIVE = 11  # alle 256 Regeln live nur bis hierher; N = 13 und 15 vorgerechnet
D_RULES_FROZEN = (13, 15)
D_T1_MAX, D_T2_MAX = 19, 20
D_NS_OPTIONS = (51, 101, 149, 301)
D_EPS_OPTIONS = (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2)
D_STARTS = 1000

SEED_MAX, DEFAULT_SEED = 999999, 2026

# ------------------------------------------------------------------------------------------------ Farben
COLOR_ALIVE = "#2F6B65"
COLOR_DEAD = "#F3F1EA"
COLOR_DENSE = "#2F6B65"
COLOR_FROZEN = "#B5483A"
COLOR_SPARSE = "#C79A2B"
COLOR_LINE = "#4c78a8"

# ------------------------------------------------------------------------------------------------ Presets
DEFAULTS = {
    "e1_scheme": "synchron", "e1_alpha": 0.80, "e1_p": DEFAULT_P, "e1_n": 32, "e1_steps": 1000,
    "e2_n": 64, "e2_t": 16000, "e2_live_alpha": 0.90, "e2_live_n": 32,
    "g_n": 10, "g_dens": 0.5, "g_diag": "0 oder +1 (je Knoten)", "g_rule": RULE_OPTIONS[0], "g_order": ORDER_OPTIONS[0],
    "gl_alpha": 0.99, "gl_eps": 0.0, "gl_steps": 100,
    "d_n": 11, "d_t1": 5, "d_t2": 6, "d_ns": 51, "d_eps": 0.0, "d_start": "Zufallsstart (jede Zelle mit Wahrscheinlichkeit ½)",
    "seed": DEFAULT_SEED,
}
D_START_OPTIONS = ("Zufallsstart (jede Zelle mit Wahrscheinlichkeit ½)", "knapp: genau (N + 1) / 2 Einsen")

PRESETS = {
    "Life synchron (Voreinstellung)": {},
    "Life α-asynchron, α = 0,80": {"e1_scheme": "α-asynchron", "e1_alpha": 0.80},
    "Einfrieren bei α = 0,94": {"e1_scheme": "α-asynchron", "e1_alpha": 0.94, "e1_steps": 3000},
    "Life zufällig sequentiell": {"e1_scheme": "zufällig sequentiell", "e1_steps": 100},
    "Goles: Gegenfall durchweg −1": {"g_diag": "durchweg −1", "g_order": "feste Reihenfolge"},
    "Gleiter ohne Störung (α = 1, ε = 0)": {"gl_alpha": 1.0, "gl_eps": 0.0},
    "Dichteaufgabe: Rauschen ε = 10⁻²": {"d_eps": 1e-2},
}
PRESET_HELP = {
    "Life synchron (Voreinstellung)": "Alle Zellen gleichzeitig, Startdichte 0,3, Torus 32 × 32, 1 000 Schritte; alle übrigen Regler auf Standard.",
    "Life α-asynchron, α = 0,80": "Je Schritt aktualisiert jede Zelle mit Wahrscheinlichkeit 0,80; Torus 32 × 32, 1 000 Schritte.",
    "Einfrieren bei α = 0,94": "α-asynchron mit α = 0,94 und 3 000 Schritte: zeigt, ob und wie viele Läufe zu einem Fixpunkt einfrieren (das Verdikt nennt die Zahl).",
    "Life zufällig sequentiell": "Jede Zelle wird je Durchlauf einmal in zufälliger Reihenfolge aktualisiert, 100 Durchläufe (das Budget kann kürzen).",
    "Goles: Gegenfall durchweg −1": "Schwellennetze mit Diagonale durchweg −1, feste Reihenfolge: hier gilt die Zusage des Satzes (nichtnegative Diagonale) nicht.",
    "Gleiter ohne Störung (α = 1, ε = 0)": "Ein Fall ohne Effekt: synchron und ohne Rauschen bleibt der Gleiter in jedem Lauf erhalten.",
    "Dichteaufgabe: Rauschen ε = 10⁻²": "Stichprobe der Dichteklassifikation mit Rauschen ε = 0,01 nach jedem Schritt.",
}

# Klassifikations-Gegenspieler in Experiment 5
SIM_N_FOR_SAMPLE = 1000
