# Synchron, asynchron, mit Rauschen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-synchron-asynchron-demo.streamlit.app/)**. Quelltext: `github.com/sebastianhanisch-net/synchron-asynchron-demo`.

Stück der Reihe **„zellularautomaten“** („Konzepte“) für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Es zeigt, dass der **synchrone Takt** (alle Zellen schalten gleichzeitig) bei Zellularautomaten ein Sonderfall ist, und misst, was sich ändert, wenn man den Takt ändert oder Rauschen zulässt. Vehikel sind Conways Spiel des Lebens („Life“) auf dem Torus, symmetrische Schwellennetze (Satz von Goles) und die Dichteklassifikation auf einem Ring. Zu Life und seinem Zustandsgraphen gehört die Demo `lebensspiel-demo`, zu Regel 184 `elementare-regeln-demo`; beide werden hier nur beim Namen genannt, nichts wird von dort übernommen.

**Modell mit erfundenen Zufallsdaten, keine Aussage über reale Systeme, keine Beratung.** Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung ist automatisiert (Tests gegen unabhängige Referenzrechnungen) und stichprobenartig von Hand.

## Warum dieses Problem

Die meisten Beispiele für Zellularautomaten rechnen synchron. Was ein Automat „tut“, hängt dann auch daran, dass alle Zellen im selben Takt schalten. Die **Kernfrage**: Hängt das Langzeitverhalten an der Uhr? Die App zählt es für drei Fälle nach: Life unter drei Takten (dazu die Zeilenreihenfolge auf kleinen Tori), symmetrische Schwellennetze (dort sagt ein Satz, was für synchron und sequentiell gilt) und eine Aufgabe auf dem Ring (Dichte klassifizieren), bei der die Regeln verschieden schalten.

**Bei Life auf dem Torus** (Zufallsstart p = 0,30, Moore-Nachbarschaft, 16 000 Schritte, Torus 64 × 64 mit 200 und 128 × 128 mit 60 Läufen je α) **hängt das Langzeitverhalten am Takt:** Bei α = 0,70, 0,80 und 0,84 friert in keinem Lauf etwas ein, der Anteil dichter Läufe ist mindestens 0,98. Die Mitte des Übergangs (Anteil dicht = ½ bei Dichteschwelle 0,10, linear zwischen Rasterpunkten im Abstand 0,02) liegt bei α ≈ 0,875 (N = 64) und α ≈ 0,882 (N = 128); bei den Dichteschwellen 0,04 bis 0,16 läge sie zwischen 0,841 und 0,884 (N = 64) bzw. zwischen 0,844 und 0,907 (N = 128), ist also keine scharfe Schwelle. Bei α = 0,90 sind 94 % (N = 64) bzw. 18 % (N = 128) der Läufe eingefroren, bei α = 0,92 und 0,94 98 % bis 100 %.

**Für symmetrische Schwellennetze** gilt gemessen, was der Satz von Goles sagt: parallel kein Netz mit Periode über 2 in 26 von 26 Messzeilen (Zufallsnetze, n = 10, 20, 50), sequentiell Fixpunkt ohne Energieanstieg in 20 von 20 Zeilen mit nichtnegativer Diagonale. **Für Life nicht**, weil Life keine Schwellenregel ist (4 × 4-Torus: Perioden 1, 2, 4 und 8).

**Ein einzelner Gleiter** überlebt bei α = 0,99 nur in 22 von 500 Läufen 100 Schritte (4,4 %, Standardfehler 0,9 Prozentpunkte; Torus 64 × 64, ein Gleiter im leeren Gitter): Einfrieren ist nicht Struktur erhalten.

**Nicht zu schreiben** (und hier nicht behauptet): „Asynchronität stabilisiert Life“ (Einfrieren erst ab α = 0,90 (N = 64) bzw. 0,92 (N = 128) in den meisten Läufen, Struktur bleibt nicht); „die Schwelle ist α = 0,88“ ohne Startdichte, Größen, Raster, Schrittzahl und Dichteschwelle; „bei α ≥ 0,90 frieren fast alle ein“ ohne N (bei N = 128 sind es 18 %); „Goles gilt für Life“; „kein einzelner Automat löst die Dichteaufgabe“ ohne „elementare Regeln, Ring, streng, N = 7 bis 15“.

## Befunde und Korrekturen gegenüber dem Plan

Alle Zahlen sind mit SplitMix64 neu gemessen (die Zahlen des Plans stammen aus einer Vormessung mit einem anderen Zufallsgenerator). Abweichungen vom Plan stehen hier, nicht versteckt:

| Aussage im Plan (Vormessung) | Neu gemessen (SplitMix64) | Folge |
|---|---|---|
| α-Übergang: Mitte 0,876 (N = 64) und 0,881 (N = 128); bei N = 128, α = 0,88 **nicht stationär** (Änderung 0,68 → 0,52), daher **keine Schwellenzahl** | Mitte 0,875 (N = 64, 200 Läufe) und 0,882 (N = 128, 60 Läufe). Das Kriterium (Änderung des Anteils dicht zwischen t = 8 000 und 16 000 höchstens 0,10) ist an **allen** Rasterpunkten erfüllt, prüft aber nur den Anteil dicht; die größte Änderung ist 0,075 (N = 64) bzw. 0,067 (N = 128), beide bei α = 0,88. Die Mitten liegen 0,007 auseinander (Maß: Anteil dicht, Dichteschwelle 0,10; mit dem Anteil eingefroren = ½ als Maß liegen sie bei 0,884 (N = 64) und 0,908 (N = 128), also 0,024 auseinander) | Nach den vorab festgelegten Kriterien (Skriptkopf von `tools/sya_make_tables.py`) darf eine Zahl genannt werden: **Mitte α ≈ 0,88** mit Raster 0,02, p = 0,3, N = 64 und 128, 16 000 Schritte und Dichteschwelle 0,10; die Lage hängt an dieser Schwelle (Mitte bei den Schwellen 0,04 bis 0,16: 0,841 bis 0,907). „Keine Schwellenzahl“ entfällt nur in diesem Sinn; „Naturkonstante“ bleibt ausgeschlossen. Der Anteil eingefroren steigt noch, bei α = 0,88 (N = 64: 41 → 77 von 200 Läufen) und bei α = 0,90 (N = 128: 0,03 → 0,18 zwischen t = 8 000 und 16 000); stationär ist nur der Anteil dicht |
| Einfrieren bei α = 0,90: 0,94 (N = 64), 0,20 (N = 128); ab α = 0,92 0,97 bis 1,00 | 0,94 (188 von 200) und 0,18 (11 von 60); bei α = 0,92 und 0,94 0,98 bis 1,00 | im Rahmen der Standardfehler; Aussage „bei α ≥ 0,90 frieren fast alle ein“ bleibt falsch ohne N |
| N = 128, α = 0,86: dicht 0,98 | 1,00 (60 von 60) | Plateau bei N = 128 reicht bis α = 0,86, bei N = 64 bis 0,84 (dicht 197 von 200, eingefroren 0) |
| Gleiter, α = 0,99, 100 Schritte: 2 % (Vormessung 2,2 %) | **22 von 500 (4,4 %)**, Untergrenze α^400 = 1,8 % | Der Plan sagt 2 %: geändert. α^(4t) ist die Wahrscheinlichkeit, dass die synchrone Bahn unbeschädigt bleibt, und damit eine Untergrenze; bei α = 0,99 liegt die Messung **darüber** (ein beschädigter Gleiter kann überleben oder sich neu bilden); die App zeigt beides nebeneinander |
| Gleiter, α = 0,999: 68,4 % (Vormessung) | **324 von 500 (64,8 %)**, Untergrenze α^400 = 67,0 % | hier liegt die Messung unter der Untergrenze, im Rahmen des Standardfehlers (2,1 Prozentpunkte), 3,6 Prozentpunkte unter der Vormessung |
| Goles, Gegenprobe n = 10, Regel A, Fixpunkte aus 2 000 Netzen, Kantendichte 0,2 / 0,5 / 0,9: Diagonale „0 oder −1“ 712, 1 180, 1 434; „durchweg −1“ 207, 602, 916 | feste Reihenfolge: 712, 1 141, 1 451; „durchweg −1“: 197, 546, 920 (zufällige Reihenfolge: 713, 1 133, 1 465 bzw. 199, 549, 937); Regel B in allen 2 000 Netzen Fixpunkt | andere Zufalls-Seeds, gleiche Aussage: negative Diagonale hat Gegenfälle, „durchweg −1“ mehr |
| Goles, Zufallsnetze: 26 von 26 Zeilen parallel höchstens Periode 2; 20 Zeilen mit Diagonale 0 oder +1: Fixpunkt, kein Energieanstieg | gleich: 26 von 26 und 20 von 20 | bestätigt |
| Handprobe „803 von 2 000 Zweierzyklen“: nicht reproduziert (Vormessung 586) | n = 10, Diagonale 0, Kantendichte 0,5, Regel A, zufälliger Start: **567** Zweierzyklen in 2 000 Netzen; 0,2: 475, 0,9: 604 | 803 bleibt nicht reproduziert, die Zeile mit Kantendichte 0,9 unterscheidet sich jetzt von der mit 0,5 |
| GKL (Radius 3, 2N Schritte, Bernoulli-½-Start): 0,856 / 0,827 / 0,818 / 0,788 bei N = 51 / 101 / 149 / 301 | 85,7 % / 83,2 % / 80,8 % / 78,7 % (10 000 Starts, Standardfehler etwa 0,4 Prozentpunkte) | bei N = 149 liegt die Vormessung 1,0 Prozentpunkte über der neuen (etwa 2,7 Standardfehler); die Zahlen der Vormessung entfallen |
| Rauschen N = 51, Paar (25, 26): 1,000 / 0,914 / 0,451 / 0,184 / 0,045 / 0,006 | 100,0 % / 91,1 % / 44,6 % / 18,6 % / 4,4 % / 0,5 % bei ε = 0 / 10⁻⁴ / 10⁻³ / 3·10⁻³ / 10⁻² / 3·10⁻² | im Rahmen der Standardfehler |
| 4 × 5-Torus, Zustände je Periode (1, 2, 4, 5, 6, 8, 10), Dichteaufgabe (kleinstes Paar, streng, großzügig) | alle Werte identisch zum Plan | bestätigt |

Zum Zähleinheiten-Hinweis des Plans: Perioden auf kleinen Tori zählen **Zustände** samt Vorläufern (4 × 5: 975 232 Zustände mit Periode 1), nicht Zyklen.

## Modell

* **Life** B3/S23, Moore-Nachbarschaft (8 Nachbarn), Torus N × N, Zufallsstart mit Dichte p (Standard 0,3). **Takte:** *synchron*; *α-asynchron* (je Schritt aktualisiert jede Zelle unabhängig mit Wahrscheinlichkeit α, Nachbarn mit alten Werten; α = 1 ist synchron); *zufällig sequentiell* (je Durchlauf alle Zellen einmal in zufälliger Reihenfolge, sofort wirksam); *fest sequentiell* (Zeilenreihenfolge, nur bei Goles und den kleinen Tori). **Rauschen ε:** nach jedem Schritt kippt jede Zelle mit Wahrscheinlichkeit ε. **Eingefroren** = Fixpunkt der synchronen Regel (für jeden Takt absorbierend), geprüft alle 10 Schritte.
* **Schwellennetze:** n Knoten, symmetrische ganzzahlige Gewichte W mit Werten −1, 0, 1 außerhalb der Diagonale, Schwellen θ in −1, 0, 1, Feld s_i = Σ_j W_ij x_j − θ_i. Regel A: neu 1 bei s ≥ 0. Regel B: neu 1 bei s > 0, 0 bei s < 0, bei s = 0 bleibt der Zustand. Diagonale: 0, „0 oder +1“ bzw. „0 oder −1“ je Knoten zufällig, „durchweg −1“.
* **Dichteklassifikation:** Ring mit N ungerade; Ziel: alles 1, wenn mehr als N/2 Einsen, sonst alles 0. **Streng** (die Aufgabe): der Zustand zur Zeit 2N ist das Ziel und bleibt es bis 3N. **Großzügig:** das Ziel wird bis zur Zeit 2N irgendwann durchlaufen. Regel 184 erhält die Zahl der Einsen, Regel 232 ist die Mehrheit aus drei Zellen; GKL ist die bekannte Regel mit Radius 3 (hier nur mit eigenen Messungen).
* **Zähleinheiten, nie ohne Nennung vergleichen:** Zeit in Schritten (ein α-Schritt aktualisiert im Mittel α·N² Zellen, ein sequentieller Durchlauf N² Einzelaktualisierungen); Anteile in Läufen; Perioden auf kleinen Tori in Zuständen samt Vorläufern (nicht in Zyklen).
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Zufall:** SplitMix64 (`sya_rng.py`, Kopie mit Kopier-Test), ein Strom je Lauf, zählerbasiert und für numpy vektorisiert (`sya_stream.py`); der Strom eines Laufs hängt nicht davon ab, wie viele andere Läufe mitrechnen. Der Vergleich einer Zahl mit einer Wahrscheinlichkeit ist eine Ganzzahl-Rechnung.
* **Live höchstens 10 s je Klick (lokal), als festes Budget:** Läufe × Schritte × N² ≤ 1,0·10⁸ Zell-Schritte, zufällig sequentiell Läufe × Durchläufe × N² ≤ 1,5·10⁶ Einzelaktualisierungen; darüber kürzt die App die Schrittzahl und nennt die gerechnete Zahl im Verdikt. Wie lange das auf Streamlit Cloud dauert, ist nicht gemessen.
* **Eingefroren und vorgerechnet** (`data/sya_tables.json`, Erzeuger `tools/sya_make_tables.py`, `--check` rechnet nach): der α-Übergang, alle Zufallsnetze-Zeilen, die Aufzählungen kleiner Netze und Tori, die Gleiter-Tabelle, die Stichproben und das Rauschen der Dichteaufgabe. Die Entscheidungskriterien stehen im Skriptkopf und wurden vor dem Lauf festgelegt; getrennte Messaufgaben haben getrennte Zufalls-Seeds.
* **Experimente:** (1) Life unter drei Takten, live mit 10 Läufen; (2) der α-Übergang aus der Tabelle, dazu ein Live-Punkt; (3) der Satz von Goles nachgezählt, live 200 Netze, dazu Aufzählungen; (4) ein Gleiter unter Takt und Rauschen; (5) die Dichteaufgabe: Paar aus Regel 184 und 232 exakt, alle 256 Regeln einzeln, Stichprobe gegen GKL.

## Befunde (gemessen, keine Behauptungen)

Jede Zahl steht in `tests/test_claims.py` (Tabellen gegen Neurechnung, Absolutaussagen mit Gegenprobe, README-Zahlen) oder in `tests/test_oracle_synchron_asynchron.py` (Rechnung gegen unabhängige Referenz).

**1. α-Übergang bei Life** (p = 0,30, Prüfzeit 16 000 Schritte; „dicht“ = nicht eingefroren und Dichte über 0,10, vorab festgelegt). Läufe dicht / eingefroren / aktiv-dünn von 200 (N = 64) bzw. 60 (N = 128):

| α | N = 64 (200 Läufe) | N = 128 (60 Läufe) |
|---|---|---|
| 0,70 | 200 / 0 / 0 | 60 / 0 / 0 |
| 0,80 | 200 / 0 / 0 | 60 / 0 / 0 |
| 0,84 | 197 / 0 / 3 | 60 / 0 / 0 |
| 0,86 | 178 / 3 / 19 | 60 / 0 / 0 |
| 0,88 | 74 / 77 / 49 | 34 / 0 / 26 |
| 0,90 | 1 / 188 / 11 | 1 / 11 / 48 |
| 0,92 | 0 / 200 / 0 | 0 / 59 / 1 |
| 0,94 | 0 / 200 / 0 | 0 / 60 / 0 |

Der Standardfehler eines Anteils aus 60 Läufen beträgt bis 0,065, aus 200 Läufen bis 0,035. **Mitte** (Anteil dicht = ½ bei Dichteschwelle 0,10, linear zwischen Rasterpunkten): 0,875 (N = 64), 0,882 (N = 128); bei den Dichteschwellen 0,04 / 0,10 / 0,16 liegt sie bei 0,884 / 0,875 / 0,841 (N = 64) und 0,907 / 0,882 / 0,844 (N = 128), also zwischen 0,841 und 0,884 (N = 64) bzw. zwischen 0,844 und 0,907 (N = 128): eine Spanne, keine scharfe Mitte. **Spannweite** (größtes α des Plateaus bis kleinstes α mit Anteil dicht höchstens 0,05, bei Dichteschwelle 0,10 und auf das Raster 0,02 gerundet): 0,84 bis 0,90 (N = 64), 0,86 bis 0,90 (N = 128). **Grenzen:** eine Startdichte, zwei Größen, ein Raster von 0,02; „dicht“ ist ein schwaches Maß; stationär ist nur der Anteil dicht (Kriterium siehe oben), der Anteil eingefroren steigt bei α = 0,88 und 0,90 noch (N = 64, α = 0,88: 41 von 200 Läufen bei t = 8 000, 77 von 200 bei 16 000). Ob die dichte Phase nur ein Endlichkeitseffekt eines absorbierenden Zustands ist, ist offen. Die Literatur (Blok und Bergersen 1999, Zusammenfassung gelesen) beschreibt einen kritischen Übergang; ihre Zahlen sind hier nicht verwendet.

| Frage | Befund (Bedingungen im Satz) |
|---|---|
| Satz von Goles, parallel | In 26 von 26 Messzeilen (Zufallsnetze, n = 10, 20, 50, 300 bis 2 000 Netze je Zeile, Gewichte und Schwellen −1, 0, 1) kein Netz mit Periode über 2; auch in den 12 Gegenprobe-Zeilen mit negativer Diagonale keines |
| Satz von Goles, sequentiell | In 20 von 20 Zeilen mit Diagonale 0 oder „0 oder +1“ Fixpunkt in allen Netzen (zufällige und feste Reihenfolge), kein Energieanstieg |
| Gegenprobe negative Diagonale (n = 10, 2 000 Netze, Regel A, Kantendichte 0,2 / 0,5 / 0,9, feste Reihenfolge) | Fixpunkt in 712, 1 141, 1 451 Netzen („0 oder −1“) bzw. 197, 546, 920 („durchweg −1“); Regel B in allen 2 000. „Nichtnegativ“ ist hinreichend, nicht notwendig |
| Aufzählung n = 3 (19 683 Netze, Diagonale −1, 0, 1 je Knoten, alle 8 Zustände, alle 6 Reihenfolgen) | parallel größte Periode 2; Netze mit mindestens einem Startzustand, der sequentiell (bei mindestens einer der 6 Reihenfolgen) nicht in einem Fixpunkt endet: Regel A mit nichtnegativer Diagonale 0, mit mindestens einer negativen Diagonale 4 468; „durchweg −1“: 394 von 729; Regel B: 0 |
| Aufzählung n = 4, Diagonale 0 (59 049 Netze) | parallel Periode höchstens 2; sequentiell (Reihenfolgen 0123 und 3210) 0 Netze mit einem Startzustand, der nicht in einem Fixpunkt endet |
| Life auf kleinen Tori (alle Zustände, Zustände je Periode des Endzyklus) | 3 × 5: alle 32 768 Zustände Periode 1; 4 × 4: 56 328 / 3 896 / 64 / 5 248 mit Periode 1 / 2 / 4 / 8; 4 × 5: Periode 1: 975 232, 2: 46 564, 4: 160, 5: 40, 6: 10 000, 8: 7 240, 10: 9 340 |
| Mehrheitsregel auf denselben Tori (Zelle plus 4 Nachbarn, symmetrisches Schwellennetz) | nur Perioden 1 und 2; sequentiell (Zeilenreihenfolge) alle Zustände im Fixpunkt. Life sequentiell (Zeilenreihenfolge): Fixpunkt in 63 639 von 65 536 (4 × 4) und 483 132 von 1 048 576 Zuständen (4 × 5) |
| Gleiter unter Takt (ε = 0, Torus 64 × 64, 500 Läufe, 100 Schritte) | α = 1: 500 von 500; α = 0,999: 324 von 500 (64,8 %); α = 0,99: 22 von 500 (4,4 %, Standardfehler 0,9 Prozentpunkte); α = 0,95: 3 von 500; α = 0,90: 1 von 500. Untergrenze α^(4t) (Wahrscheinlichkeit, dass die synchrone Bahn unbeschädigt bleibt) bei t = 100: 67,0 % bzw. 1,8 % (α = 0,999 bzw. 0,99); bei α = 0,99 liegt die Messung darüber |
| Gleiter unter Rauschen (α = 1, sonst gleich) | ε = 10⁻⁶: 99,4 %; 10⁻⁵: 97,0 %; 10⁻⁴: 76,6 %; 3·10⁻⁴: 36,4 %; 10⁻³: 6,4 % der Läufe mit Gleiter bei t = 100: der Anteil fällt stetig; eine Schwelle ist in diesem Bereich (5 Punkte, t = 100, Torus 64 × 64) nicht erkennbar |
| Dichteaufgabe, Paar (t1 Schritte Regel 184, dann t2 Schritte Regel 232), alle 2^N Zustände, N = 7, 9, …, 19 | kleinstes Paar ((N − 3) / 2, (N − 1) / 2), also (2, 3) bei N = 7 bis (8, 9) bei N = 19; kleineres t1 gelingt bis t2 = N + 1 nicht; das Paar der Handprobe ((N − 1) / 2, (N + 1) / 2) funktioniert, ist **nicht minimal**. Für 7 Größen gemessen, **kein Beweis** |
| 256 elementare Regeln einzeln (alle Zustände, Zeitfenster 2N) | **streng** (Zustand zur Zeit 2N ist das Ziel und bleibt es bis 3N): bei N = 7, 9, 11, 13, 15 löst keine Regel die Aufgabe (bestes Ergebnis bei N = 7: 65 von 128). **Großzügig** (Ziel bis 2N irgendwann durchlaufen): N = 7 vier Regeln (122, 126, 129, 161); N = 9, 11, 13 keine; N = 15 keine (beste 32 483 von 32 768, Regeln 122 und 161) |
| Stichprobe (10 000 Starts, Paar ((N − 1) / 2, (N + 1) / 2)) und GKL | Paar: 100,0 % (in 10 000 von 10 000 Starts richtig) für N = 51, 101, 149, 301, auch bei knappem Start; GKL (Radius 3, 2N Schritte, Bernoulli-½-Start): 85,7 %, 83,2 %, 80,8 %, 78,7 % (Stichprobenwerte, Standardfehler etwa 0,4 Prozentpunkte: die letzte Stelle ist nicht belastbar) |
| Rauschen (N = 51, knapper Start, Paar (25, 26), 10 000 Läufe) | ε = 0 / 10⁻⁴ / 10⁻³ / 3·10⁻³ / 10⁻² / 3·10⁻²: 100,0 % / 91,1 % / 44,6 % / 18,6 % / 4,4 % / 0,5 % |
| Zell-α bei Regel 184 | für 9 520 von 16 384 Paaren (N = 7, Zustand mal Auswahl der aktualisierten Zellen) ändert sich die Zahl der Einsen: keine Fahrzeugreihenfolge, Test verlangt > 0 |

## Ehrliche Grenzen

* **Eine Startdichte, zwei Größen.** Der α-Übergang ist bei p = 0,3 und N = 64 und 128 gemessen. Für andere Startdichten und Größen ist er nicht gemessen; das ist kein Fall „ohne Übergang“.
* **„Dicht“ (Dichte über 0,10) ist ein schwaches Maß, und die Lage der Mitte hängt an dieser Schwelle** (Befund 1). Es sagt nicht, ob das Gitter lebendige Struktur zeigt oder nur Oszillatoren füllen. „Eingefroren“ ist im endlichen Torus absorbierend; die dichte Phase kann eine lange lebende Phase sein, kein stabiler Zustand.
* **Einfrieren ist nicht Struktur erhalten.** Wo Läufe einfrieren, ist das Gitter ein Fixpunkt (kein Gleiter, keine Oszillation).
* **Der Satz von Goles ist hier nachgezählt, nicht bewiesen.** Die Zählung gilt für Zufallsnetze mit Gewichten −1, 0, 1, n ≤ 50 und eine Aufzählung bis n = 4; für gerichtete Netze oder größere Gewichte ist nichts gemessen. Das Original des Satzes ist nicht gelesen.
* **Kleine Tori sind keine Modelle großer Tori.**
* **Dichteaufgabe:** die Aussage „keine elementare Regel löst sie streng“ gilt für N = 7 bis 15 (Ring, 256 Regeln, alle Zustände); N = 17 und 19 sind für die 256 Regeln nicht gemessen. Das kleinste Paar ist für 7 Größen gemessen, **kein Beweis**.
* **Literatur:** Zahlen aus der Literatur werden nicht verwendet; die genannten Arbeiten sind nur als Zusammenfassungen gelesen.
* **Cloud:** Rechenzeiten sind nur lokal geschätzt; ein Faktor 3 bis 5 für Streamlit Cloud ist Annahme, nicht Messung. Eine Sichtprüfung im Browser steht aus.
* Modell mit erfundenen Zufallsdaten: keine Aussage über reale Systeme, keine Beratung.

## Tests

**253 Tests**; die Suite lief lokal einmal in 140 Sekunden (keine geprüfte Zeit; der 4 × 5-Torus braucht davon 32 Sekunden). `tests/test_app_smoke.py` ist der Rauchtest der Vorlage (jeder Button, jeder Regler an beiden Rändern). Zusammensetzung:

* `test_oracle_synchron_asynchron.py`: Orakel gegen die **Definition** mit unabhängigem Referenzcode (`tests/refs.py`: Listen, Mengen, Tupel, Schleifen; kein numpy im Rechenweg): Life-Schritt gegen Schleife mit Nachbarzählung, Blinker, Gleiter, Pulsar und Pentadecathlon von Hand, α-Schritt (neu auf der Menge, alt außerhalb; Blinker α⁴), sequentielle Durchläufe, Gleiter-Erkennung in allen Phasen, Drehungen und Spiegelungen (nicht Blinker, Block, Boot), Perioden kleiner Tori gegen Pfadverfolgung, Regeln 184 und 232 aus der Wolfram-Nummer, Paartabelle und Einzelregeln gegen Tupelrechnung (streng und großzügig getrennt), GKL-Schritt, Energieformel gegen direkte Differenz, Goles-Netze gegen Listenverfahren.
* `test_stream.py`: der vektorisierte SplitMix64 ist Wert für Wert gleich der Klasse in `sya_rng.py`; Kopier-Test gegen die Vorlage; Schwelle `ceil(p·2^53)`.
* `test_claims.py`: Absolutaussagen mit Gegenprobe (parallel nie über Periode 2: Aufzählung findet 0; sequentiell Fixpunkt: negative Diagonale hat Gegenfälle, Test verlangt > 0; Life erfüllt Goles nicht; Zell-α erhält die Einsenzahl nicht, Test verlangt > 0), Tabellen gegen Neurechnung, jede Zahl der README.
* `test_verdicts.py`: jeder Zweig jedes Verdikts, die Ränder, Zahlenformate. `test_edge_cases.py`: Torus N = 1 und 2, α = 1 und 0, ε = 0 und 1, leere und volle Gitter. `test_budget.py`: Budgets als Zahlen, nie die Uhr.
* `test_presets.py`, `test_layout.py`, `test_app.py`, `test_footer.py`: Presets, Layout (jeder Regler hebt die Hervorhebung auf), AppTest für Standard, jedes Preset und jeden Regler an beiden Rändern, Live-Punkt, Zufalls-Seed, Footer. `test_modul_frisch.py`, `test_runtime_imports.py`: Hilfsmodule neu laden, Laufzeit-Importe.

`python tools/sya_make_tables.py --check` rechnet alle Blöcke außer dem α-Übergang nach und vom α-Übergang drei Zellen (erste 12 Läufe); `--check --full` rechnet auch alle α-Zellen nach (rund 45 Minuten).

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-App: Kopf, Kernfrage, fünf Experimente, Grenzen, Formeln |
| `sya_constants.py` | Reglergrenzen, Budgets, Farben, Presets und ihre Hilfetexte |
| `sya_rng.py` | SplitMix64 (Kopie der Vorlage, Kopier-Test) |
| `sya_stream.py` | zählerbasierte SplitMix64-Ströme für numpy, ein Strom je Lauf |
| `sya_life.py` | Life-Schritt, die Takte, Läufe mit Einfrier-Prüfung, Gleiter-Erkennung |
| `sya_torus.py` | alle Zustände kleiner Tori: Nachfolgertabelle, Perioden, Zeilenreihenfolge |
| `sya_goles.py` | Schwellennetze: Zufallsnetze, parallel und sequentiell, Energie, Aufzählung |
| `sya_density.py` | Ring: elementare Regeln, Paartabelle, Einzelregeln, GKL, Stichproben |
| `sya_evaluation.py` | Budget, Anteile aus den Tabellen, Verdikte als reine Funktionen |
| `sya_text.py` | Texte der App und Kennzahlen, die App und README gemeinsam nennen |
| `sya_visualization.py` | Gitterbild und Plotly-Figuren |
| `sya_presets.py` | Permalink, Presets, Zufalls-Seed-Button |
| `sya_tables.py` | Zugriff auf die eingefrorenen Tabellen |
| `sya_layout.py` | fester Kopf (Stylesheet) |
| `modul_frisch.py` | Hilfsmodule nach einem Update neu laden (Streamlit Cloud) |
| `data/sya_tables.json` | eingefrorene Messtabellen |
| `tools/sya_make_tables.py` | Erzeuger der Tabellen (`--check`) |
| `tests/` | Orakel, Claims, Verdikte, Randfälle, Budget, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* Das Spiel von Nowak und May (`netzwerk-kooperation-demo`) synchron gegen asynchron: nicht gemessen, hier nicht nachgeholt.
* Startdichten außer 0,3 und Größen außer 64 und 128 im α-Übergang; Läufe bis 10⁵ Schritte für eine stationäre Bestimmung.
* Zell-α-Aktualisierung als Verkehrsmodell: die α-Aktualisierung von Regel 184 erhält die Zahl der Einsen nicht (siehe 🚧 in der App) und ist keine Fahrzeugreihenfolge; Verkehr ist hier nicht gemessen.
* Gerichtete Netze und Gewichte außerhalb von −1, 0, 1 beim Satz von Goles.
* Die 256 Regeln einzeln für N = 17 und 19; GKL mit anderen Radien; Rauschen für Life im Torus (ε > 0 nur beim Gleiter).
* Eine Lizenz des eigenen Codes ist noch nicht festgelegt.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
