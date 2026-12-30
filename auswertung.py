"""Vergleicht die trainierten Netze mit dem CNN aus rfa-partikel, auf denselben Testkörnern.

    python auswertung.py                     Netze aus ergebnisse/ -> ergebnisse/ergebnisse.json und Abbildungen
    python auswertung.py --ausgabe probe     anderer Ordner

Der Testsatz (Startwert 3) kommt aus dem Original-Simulator. Die Vorhersagen des alten CNN und die
Bayes-Näherung liegen im Submodul (simulation/ergebnisse/vorhersagen.npz) und beziehen sich auf dieselben Körner.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from netz import SpektrenNetz, vorhersage
from simulator import KLASSEN, fb

HIER = Path(__file__).resolve().parent
ALT = Path(fb.__file__).parent / "ergebnisse"
MESSZEITEN = {"2 ms": 0.002, "10 ms": 0.010, "50 ms": 0.050}
GROESSEN = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]          # mm, wie in rfa-partikel
BAYES_BIS = 4                                           # nur unter 1 mm ist die Bayes-Näherung brauchbar
STIL = {"neu": ("dieses Netz", "#C4611A", "o", "-"), "alt": ("CNN aus rfa-partikel", "#0B5FA5", "s", "--"),
        "bayes": ("Bayes-Näherung (unter 1 mm)", "#6B6B6B", "^", ":")}


def differenz_ki(a, b, lauf, n=2000):
    """Mittlere Differenz a - b mit 95-%-Intervall. Gezogen werden ganze Bandläufe (Nachbarn sind abhängig)."""
    d = np.array([(a[lauf == l] - b[lauf == l]).mean() for l in np.unique(lauf)])
    zug = np.random.default_rng(0).integers(len(d), size=(n, len(d)))
    return [float(d.mean()), *map(float, np.percentile(d[zug].mean(1), [2.5, 97.5]))]


def vergleiche(netze):
    band, alt, bericht = fb.Foerderband(), np.load(ALT / "vorhersagen.npz"), {}
    matrix = None
    for ms, t in MESSZEITEN.items():
        test = fb.datensatz(band, 40, t, seed=3)
        y = test["klasse"]
        assert (alt[f"{ms}/klasse"] == y).all(), "Testkörner passen nicht zu den gespeicherten Vorhersagen"
        p = [vorhersage(netz, test["spektrum"]).argmax(1) for netz in netze]
        je_netz = np.array([q == y for q in p], float)
        treffer = {"neu": je_netz.mean(0),
                   "alt": np.mean([alt[f"{ms}/cnn{s}"] == y for s in range(3)], axis=0),
                   "bayes": (alt[f"{ms}/bayes"] == y).astype(float)}
        fach = np.digitize(test["durchmesser"], GROESSEN[1:-1])
        bericht[ms] = {
            "genauigkeit": {k: float(v.mean()) for k, v in treffer.items()},
            "neu_je_startwert": je_netz.mean(1).tolist(),
            "neu_minus_alt": differenz_ki(treffer["neu"], treffer["alt"], test["lauf"]),
            "nach_groesse": {k: [float(v[fach == g].mean()) for g in range(len(GROESSEN) - 1)]
                             for k, v in treffer.items()}}
        if ms == "10 ms":
            matrix = np.zeros((len(KLASSEN), len(KLASSEN)))
            for q in p:
                np.add.at(matrix, (y, q), 1)
            matrix /= matrix.sum(1, keepdims=True)
        g, (d, u, o) = bericht[ms]["genauigkeit"], bericht[ms]["neu_minus_alt"]
        print(f"{ms:>6}: neu {g['neu']:.1%}  alt {g['alt']:.1%}  Differenz {100 * d:+.1f} Punkte "
              f"({100 * u:+.1f} bis {100 * o:+.1f})", flush=True)
    return bericht, matrix


def fig_groesse(bericht, pfad):
    namen = [f"{a:g}–{b:g}".replace(".", ",") for a, b in zip(GROESSEN, GROESSEN[1:])]
    fig, achsen = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, layout="constrained")
    for ax, (ms, b) in zip(achsen, bericht.items()):
        for k, (name, farbe, marke, linie) in STIL.items():
            werte = 100 * np.array(b["nach_groesse"][k][:BAYES_BIS if k == "bayes" else None])
            ax.plot(range(len(werte)), werte, color=farbe, marker=marke, ls=linie, lw=2, ms=8,
                    mec="white", mew=1.5, label=name)
        ax.set_xticks(range(len(namen)), namen, fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#E3E3E3", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Messzeit {ms}", loc="left", fontsize=11)
        ax.set_xlabel("Korndurchmesser (mm)")
        ax.spines[["top", "right"]].set_visible(False)
    achsen[0].set_ylabel("richtig erkannt (%)")
    fig.legend(*achsen[0].get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False)
    fig.savefig(pfad, dpi=150)
    plt.close(fig)


def fig_verwechslung(matrix, pfad):
    fig, ax = plt.subplots(figsize=(6.6, 5.8), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(matrix):
        if v >= 0.005:
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=10, color="white" if v > 0.55 else "#222222")
    ax.set_xticks(range(len(KLASSEN)), KLASSEN, rotation=45, ha="right")
    ax.set_yticks(range(len(KLASSEN)), KLASSEN)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("tatsächlich")
    ax.set_title("Vorhersagen je Klasse in %, Messzeit 10 ms", loc="left", fontsize=11)
    ax.spines[:].set_visible(False)
    fig.savefig(pfad, dpi=150)
    plt.close(fig)


def main(ausgabe):
    ausgabe = Path(ausgabe)
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    dateien = sorted(ausgabe.glob("netz_*.pt"))
    if not dateien:
        raise SystemExit(f"Keine Netze in {ausgabe}. Erst training.py laufen lassen.")
    netze = []
    for datei in dateien:
        netz = SpektrenNetz(len(KLASSEN)).to(geraet)
        netz.load_state_dict(torch.load(datei, map_location=geraet, weights_only=True))
        netze.append(netz)
    print(f"{len(netze)} Netze aus {ausgabe}")
    bericht, matrix = vergleiche(netze)
    inhalt = dict(klassen=KLASSEN, groessen_mm=GROESSEN, netze=[d.name for d in dateien], messzeiten=bericht,
                  verwechslung_10ms=matrix.tolist())
    (ausgabe / "ergebnisse.json").write_text(json.dumps(inhalt, indent=1, ensure_ascii=False), encoding="utf-8")
    fig_groesse(bericht, ausgabe / "genauigkeit.png")
    fig_verwechslung(matrix, ausgabe / "verwechslung.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Vergleicht die Netze mit dem CNN aus rfa-partikel.")
    p.add_argument("--ausgabe", default=HIER / "ergebnisse")
    main(p.parse_args().ausgabe)
