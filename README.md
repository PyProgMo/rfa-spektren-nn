# RFA-Spektren: neuronales Netz auf der GPU

Ein neuronales Netz erkennt am Röntgenfluoreszenz-Spektrum, aus welchem Metall ein Korn auf dem Förderband
besteht. Die Spektren kommen aus der Simulation [rfa-partikel](https://github.com/PyProgMo/rfa-partikel), die
hier als Submodul in `simulation/` liegt. **Alle Daten sind simuliert.**

Neu gegenüber rfa-partikel:

- **Der Simulator läuft in PyTorch auf der GPU** und erzeugt die Trainingsspektren während des Trainings. Kein
  Spektrum kommt zweimal vor. In rfa-partikel waren es 30.000 feste Spektren, hier sind es 6,1 Millionen je Netz.
- **Das Netz ist größer:** ein 1D-ResNet mit 812.808 Parametern statt eines CNN mit 76.232.

Die Frage dahinter: Wie viel bringen mehr Daten und ein größeres Netz? Viel Luft ist nicht. Bei 10 ms Messzeit und
Körnern unter 1 mm erreicht das alte CNN 50,1 %, die Bayes-Näherung 52,6 %.

## Ergebnis

Der Lauf auf der GPU steht noch aus. Vergleichswerte aus rfa-partikel (acht Klassen, Raten ergibt 12,5 %):

| Messzeit | CNN aus rfa-partikel | dieses Netz |
|---|---|---|
| 2 ms | 55,7 % | – |
| 10 ms | 64,2 % | – |
| 50 ms | 69,9 % | – |

## Starten

```bash
git clone --recurse-submodules https://github.com/PyProgMo/rfa-spektren-nn
pip install -r requirements.txt      # AMD Radeon VII / MI50: requirements-rocm-gfx906.txt, Anleitung in der Datei
pytest                               # stimmt der Simulator mit dem Original überein? unter 1 min
./gpu_job.sh                         # GPU prüfen, drei Netze trainieren, auswerten -> ergebnisse/
```

`gpu_job.sh` nimmt das Python aus `~/.venvs/rfa-spektren-nn`, ein anderes geht mit `PY=... ./gpu_job.sh`. Nach einem
Abbruch startet man es einfach neu: Es macht beim letzten Zwischenstand weiter (alle 1.000 Schritte).
Eine Radeon VII schafft rund 800 bis 1.100 Spektren/s, das sind 1,5 bis 2 Stunden je Netz.
Eine CPU schafft nur rund 100 Spektren/s und reicht damit nur für Probeläufe:

```bash
python training.py --geraet cpu --schritte 30 --batch 128 --alle 30 --ausgabe probe
```

## Aufbau

| Datei | Inhalt |
|---|---|
| `simulation/` | Submodul rfa-partikel: Physik, Klassen, Annahmen, altes CNN |
| `simulator.py` | derselbe Simulator in PyTorch, stapelweise |
| `netz.py` | das 1D-ResNet |
| `training.py` | Training mit laufend neu simulierten Spektren |
| `auswertung.py` | Vergleich mit dem alten CNN auf denselben Testkörnern, Abbildungen |
| `test_simulator.py` | PyTorch-Simulator gegen Original |
| `pruefe_gpu.py` | GPU gegen CPU: Simulation, Zufallszahlen, Gradienten, Tempo |
| `gpu_job.sh` | alles nacheinander |

## Was geprüft ist

- **Simulator:** Für dieselben Körner weichen die erwarteten Spektren um weniger als 0,2 % vom Original ab. Das alte
  CNN erkennt die neuen Spektren so gut wie die alten.
- **Auswertung:** Mit dem alten CNN liefert `auswertung.py` genau die in rfa-partikel gespeicherten Vorhersagen.
- **Test:** Die Testkörner kommen aus dem Original-Simulator (Startwert 3). Training und Netzwahl sehen sie nicht.

## Gut zu wissen

- **Radeon VII / MI50 (gfx906):** `netz.py` schaltet MIOpen ab, weil ein Faltungsnetz damit abstürzte („Memory access
  fault“). Die GPU 0 nicht über `ROCR_VISIBLE_DEVICES` auswählen, wenn dort eine nicht unterstützte Karte steckt.
- **Unterschied zum Original:** Im Training liegen die Körner eines Stapels auf einem Ring statt auf einem Bandstück
  mit zwei Enden, und jedes Korn hat seine eigene Messzeit.
- **Grenzen:** Es gelten alle [Grenzen der Simulation](simulation/README.md#grenzen-der-simulation). Ob das Netz echte
  Spektren erkennt, ist offen.
