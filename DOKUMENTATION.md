# Technische Dokumentation

Wie Simulator, Netz und Training funktionieren, warum sie so gebaut sind und wie man sie ändert. Ergebnisse und
Kurzfassung stehen in der [README](README.md). Die Physik (Röhre, Korn, Detektor, Förderband) ist in der
[Dokumentation von rfa-partikel](https://github.com/PyProgMo/rfa-partikel/blob/main/DOKUMENTATION.md) beschrieben.

1. [Einrichten](#1-einrichten)
2. [Befehle](#2-befehle)
3. [Simulator](#3-simulator)
4. [Netz](#4-netz)
5. [Training](#5-training)
6. [Auswertung](#6-auswertung)
7. [Netz benutzen](#7-netz-benutzen)
8. [Ergebnisdateien](#8-ergebnisdateien)
9. [Prüfungen](#9-prüfungen)
10. [Entscheidungen und Gründe](#10-entscheidungen-und-gründe)
11. [Bekannte Grenzen](#11-bekannte-grenzen)
12. [Ändern und erweitern](#12-ändern-und-erweitern)
13. [Fehler beheben](#13-fehler-beheben)

## 1. Einrichten

Getestet mit Python 3.12 und PyTorch 2.14 unter Linux.

```bash
git clone --recurse-submodules https://github.com/PyProgMo/rfa-spektren-nn
cd rfa-spektren-nn
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

- **Submodul vergessen?** `git submodule update --init` holt `simulation/` nach.
- **NVIDIA oder neuere AMD-Karten:** erst das passende PyTorch nach der Anleitung auf pytorch.org installieren, dann
  `requirements.txt`. Getestet ist hier nur die Radeon VII.
- **AMD Radeon VII / MI50 (gfx906):** `requirements-rocm-gfx906.txt` statt `requirements.txt`, mit Python 3.12. Die
  Anleitung steht oben in der Datei. Die Pakete kommen aus dem Nightly-Index von AMD und können dort verschwinden.

## 2. Befehle

| Befehl | Was passiert |
|---|---|
| `./gpu_job.sh` | alles: GPU prüfen, drei Netze trainieren, auswerten |
| `python pruefe_gpu.py` | rechnet die GPU dasselbe wie die CPU? Gibt am Ende das Tempo aus |
| `python training.py --seed 0` | ein Netz trainieren |
| `python auswertung.py` | Netze mit dem alten CNN vergleichen, Abbildungen zeichnen |
| `pytest` | PyTorch-Simulator gegen das Original prüfen |

`gpu_job.sh` überspringt Netze, die schon in `ergebnisse/` liegen. Weil die trainierten Netze zum Repo gehören, wertet
ein frischer Klon nur aus. Zum Neutrainieren vorher `ergebnisse/netz_*.pt` löschen.

Optionen von `training.py`:

| Option | Standard | Bedeutung |
|---|---|---|
| `--seed` | 0 | Startwert für Gewichte und Daten |
| `--schritte` | 12.000 | Trainingsschritte |
| `--batch` | 512 | Spektren je Schritt |
| `--lr` | 0,002 | größte Lernrate |
| `--geraet` | GPU, wenn vorhanden | `cuda` (auch für AMD) oder `cpu` |
| `--ausgabe` | `ergebnisse` | Zielordner. Auch `auswertung.py` kennt diese Option |
| `--alle` | 1.000 | Schritte zwischen Validierung und Zwischenstand |

## 3. Simulator

`simulator.py` rechnet dieselbe Physik wie `simulation/physik.py` und `simulation/foerderband.py`, aber für viele
Körner auf einmal und auf der GPU. Stoffdaten, Klassen und Annahmen liest er aus dem Submodul. Nur die Grenzen der
Zufallszahlen für Mischungen und Kornform stehen doppelt im Code (siehe [Abschnitt 12](#12-ändern-und-erweitern)).

`Simulator.stapel(n, messzeit)` liefert `n` gemessene Spektren `[n, 1024]` und ihre Klassen `[n]`:

1. **Körner würfeln:** Klasse, Zusammensetzung, Durchmesser, Form, Lage auf dem Band und Messzeit.
2. **Spektrum je Korn** (`korn`): Sherman-Gleichung für 46 Linien und 375 Energien der Röhre.
3. **Nachbarn und Band** (`erwartet`): je drei Nachbarn auf beiden Seiten, gewichtet mit dem Strahlprofil, dazu der
   Untergrund des Bands.
4. **Detektor** (`_detektor`): Drift der Energieskala, Pile-up, Totzeit.
5. **Zählrauschen:** Poisson.

Unterschiede zum Original:

| | rfa-partikel | hier |
|---|---|---|
| Genauigkeit der Zahlen | float64 | float32 |
| Anordnung | Bandstück mit 250 Körnern und zwei Enden | Ring, jedes Korn hat auf beiden Seiten Nachbarn |
| Messzeit im Training | je Bandstück eine | je Korn eine, 2 bis 50 ms |

Mit gleichem Startwert, Gerät und gleicher PyTorch-Version kommen dieselben Daten heraus. CPU und GPU würfeln
verschieden.

## 4. Netz

`netz.py` enthält ein 1D-ResNet mit 812.808 Parametern. Eingabe sind die Zählungen in 1024 Kanälen zu 20 eV. Die Wurzel
zieht das Netz selbst, damit das Rauschen in allen Kanälen ähnlich groß ist.

| Schicht | Ausgabe (Kanäle × Länge) | Parameter |
|---|---|---|
| Faltung (Kern 9, Schritt 2), BatchNorm, ReLU | 32 × 512 | 352 |
| Block | 32 × 512 | 14.464 |
| Block, Schritt 2 | 64 × 256 | 45.440 |
| Block | 64 × 256 | 57.600 |
| Block, Schritt 2 | 128 × 128 | 180.992 |
| Block, Schritt 2 | 128 × 64 | 246.528 |
| Faltung (Kern 1), ReLU | 32 × 64 | 4.128 |
| Flatten, zwei lineare Schichten | 8 | 263.304 |

Ein Block besteht aus zwei Faltungen mit Kern 7 und BatchNorm. Sein Eingang wird am Ende wieder addiert.

## 5. Training

- **Daten:** jeder Schritt simuliert 512 neue Spektren. In 12.000 Schritten sind das 6,1 Millionen, keines kommt
  zweimal vor. Auswendiglernen kann das Netz deshalb nicht, Dropout fehlt.
- **Verfahren:** Kreuzentropie, AdamW (weight decay 0,001), Lernrate nach OneCycle.
- **Validierung:** 5.000 Körner aus dem Original-Simulator (Startwert 2). Sie dient nur zur Kontrolle, gespeichert wird
  immer der letzte Stand.
- **Zwischenstand:** alle 1.000 Schritte in `zwischenstand_<seed>.pt`, mit Gewichten, Optimierer, Lernrate und
  Zufallszahlen. Derselbe Befehl macht dort weiter. Am Ende wird die Datei gelöscht.
- **Dauer:** 95 bis 124 min je Netz auf einer Radeon VII, bei 0,8 GB Grafikspeicher.

| Startwerte | wofür |
|---|---|
| 0, 1, 2 | Gewichte der drei Netze |
| 1000 + Startwert | Trainingsdaten |
| 2 | Validierung, wie in rfa-partikel |
| 3 | Test, wie in rfa-partikel |

## 6. Auswertung

`auswertung.py` erzeugt den Testsatz aus rfa-partikel neu: 40 Bandläufe zu 250 Körnern je Messzeit (2, 10 und 50 ms).
Die Vorhersagen des alten CNN und die Bayes-Näherung liest es aus `simulation/ergebnisse/vorhersagen.npz`. Vorher prüft
es, dass die Testkörner zu den gespeicherten Vorhersagen passen.

- **Genauigkeit:** Mittel aus den drei Startwerten, beim alten CNN ebenso. Die Netze stimmen nicht gemeinsam ab.
- **95-%-Intervall:** durch Ziehen ganzer Bandläufe, weil Nachbarn im selben Lauf voneinander abhängen. Die Streuung
  zwischen den Startwerten ist nicht enthalten.
- **Bayes-Näherung:** eine Schätzung der bestmöglichen Genauigkeit. Sie ist bei vielen Zählungen zu niedrig und wird
  deshalb nur für Körner unter 1 mm gezeichnet. Auch dort liegt das Netz stellenweise darüber.

## 7. Netz benutzen

Aus dem Projektordner heraus:

```python
import torch
from netz import SpektrenNetz, vorhersage
from simulator import KLASSEN, Simulator

netz = SpektrenNetz(len(KLASSEN))
netz.load_state_dict(torch.load("ergebnisse/netz_0.pt", map_location="cpu"))

spektren, klasse = Simulator("cpu", seed=5).stapel(200, messzeit=0.010)     # 200 Körner, je 10 ms
p = vorhersage(netz, spektren)                                              # [200, 8] Wahrscheinlichkeiten
print("richtig erkannt:", (p.argmax(1) == klasse.numpy()).mean())           # rund 0,66
```

Eigene Spektren müssen dieses Format haben: `float32`, Form `[n, 1024]`, **rohe Zählungen** (nicht normiert, keine
Wurzel), Kanal 0 beginnt bei 3.000 eV, jeder Kanal ist 20 eV breit, Messzeit 2 bis 50 ms. Das Netz kennt nur die acht
Klassen und den simulierten Aufbau. Bei anderem Material nennt es trotzdem eine der acht Klassen.

## 8. Ergebnisdateien

| Datei in `ergebnisse/` | Inhalt |
|---|---|
| `netz_<seed>.pt` | Gewichte (`state_dict`) |
| `training_<seed>.json` | Einstellungen, Gerät, PyTorch-Version und Verlauf: Verlust, Validierung, Tempo |
| `ergebnisse.json` | Kennzahlen des Vergleichs |
| `genauigkeit.png`, `verwechslung.png` | Abbildungen |

Felder in `ergebnisse.json` unter `messzeiten`, je Messzeit (`neu`: dieses Netz, `alt`: CNN aus rfa-partikel):

| Feld | Bedeutung |
|---|---|
| `genauigkeit` | Anteil richtig erkannter Körner |
| `neu_je_startwert` | dasselbe für jedes der drei Netze |
| `neu_minus_alt` | Differenz, untere und obere Grenze des 95-%-Intervalls |
| `nach_groesse` | Genauigkeit je Größenklasse, Grenzen in `groessen_mm` |

`verwechslung_10ms` ist die Verwechslungsmatrix: Zeilen sind die tatsächlichen Klassen, jede Zeile hat die Summe 1.

## 9. Prüfungen

| Prüfung | Datei | Ergebnis |
|---|---|---|
| gleiche Körner, gleiche erwartete Spektren wie im Original | `test_simulator.py` | Abweichung unter 0,2 % je Korn |
| Zusammensetzung und mittlere Zählung je Klasse | `test_simulator.py` | stimmen im Rahmen der Statistik |
| das alte CNN auf Spektren des neuen Simulators | `test_simulator.py` | so gut wie auf den alten |
| Simulation auf GPU und CPU | `pruefe_gpu.py` | Abweichung 9 · 10⁻⁷ |
| Gradienten auf GPU und CPU | `pruefe_gpu.py` | Abweichung 5 · 10⁻⁴ |

Einmal von Hand geprüft, nicht Teil der Tests:

- Ein abgebrochener und fortgesetzter Probelauf auf der CPU endet mit denselben Gewichten wie ein durchgehender.
- Mit dem alten CNN liefert `auswertung.py` alle 30.000 gespeicherten Vorhersagen aus rfa-partikel.

## 10. Entscheidungen und Gründe

| Entscheidung | Grund |
|---|---|
| Spektren während des Trainings erzeugen | das alte CNN lernte seine 30.000 Spektren teilweise auswendig |
| rfa-partikel als Submodul mit festem Stand | eine Quelle für die Physik, Ergebnisse bleiben nachvollziehbar |
| Test mit dem Original-Simulator | dieselben Körner wie beim alten CNN, unabhängig vom neuen Code |
| `Flatten` statt Global Pooling | die Lage eines Peaks verrät das Element |
| Messzeit je Korn | sonst hätte ein Stapel nur ein oder zwei Messzeiten |
| letzter Stand statt bestem Validierungswert | ohne feste Trainingsdaten droht keine Überanpassung |
| MIOpen aus | die Faltungen stürzten damit auf der Radeon VII ab |

## 11. Bekannte Grenzen

- **Nur simulierte Daten.** Ob das Netz echte Spektren erkennt, ist offen. Es gelten alle
  [Grenzen der Simulation](https://github.com/PyProgMo/rfa-partikel#grenzen-der-simulation).
- **Keine Klasse „Sonstiges“.** Kunststoff, Lot, Stahl oder Aluminium ordnet das Netz einem der acht Metalle zu.
- **Gleich häufige Klassen.** In echtem Material sind Au, Ta und Nd selten, die Trefferquoten wären andere.
- **Daten und Netzgröße wurden zusammen geändert.** Welcher Teil des Gewinns woher kommt, ist nicht getrennt.
- **Hyperparameter sind nicht optimiert.**
- **Ein Lauf auf der GPU ist nicht unbedingt bitgenau wiederholbar.** Geprüft ist das nur auf der CPU.

## 12. Ändern und erweitern

**Annahmen der Simulation** (Zählrate, Strahlfleck, Korngrößen) stehen als Konstanten in `simulation/`. Der neue
Simulator übernimmt sie. Danach neu trainieren. Der Vergleich mit dem alten CNN gilt dann nicht mehr, denn dessen
Vorhersagen gehören zum alten Stand.

**Doppelt im Code** stehen die Grenzen für Mischungen (10 bis 90 %, NdFeB 27 bis 33 % Nd) und Kornform (0,6 bis 1,4 und
0,7 bis 1,3). Sie müssen in `simulation/foerderband.py` und `simulator.py` gleich sein. `pytest` meldet Abweichungen bei
den Mischungen.

**Neue Klasse:** in `foerderband.KLASSEN` ergänzen. Reine Metalle und Zweistoffmischungen wie `"Au-Nd"` funktionieren
sofort, andere brauchen einen Zweig in beiden Funktionen `zusammensetzung()`. Die Tests und die Auswertung mit dem alten
CNN passen danach nicht mehr, weil es nur acht Klassen kennt.

**Neueren Stand von rfa-partikel übernehmen:** `git submodule update --remote`, dann `pytest`.

## 13. Fehler beheben

| Meldung | Ursache und Abhilfe |
|---|---|
| `No module named 'foerderband'` | Submodul fehlt: `git submodule update --init` |
| `Memory access fault by GPU node` | MIOpen auf gfx906. `netz.py` schaltet es ab, eigener Code muss `netz` vor der ersten Faltung importieren |
| `No CUDA GPUs are available` trotz Karte | `ROCR_VISIBLE_DEVICES` zeigt auf eine nicht unterstützte Karte: Variable löschen |
| `Skipping unsupported GPU` | nur ein Hinweis, eine zweite Karte wird nicht unterstützt |
| `Invalid entry point name ... amdclang++` | uv lehnt ein AMD-Paket ab: mit pip installieren |
| `zwischenstand_0.pt gehört zu einem Lauf mit ...` | andere Einstellungen als beim abgebrochenen Lauf: Datei löschen oder `--ausgabe` ändern |
