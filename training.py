"""Trainiert das Netz auf laufend neu simulierten Spektren. Kein Spektrum kommt zweimal vor.

    python training.py                 voller Lauf: 12.000 Schritte zu 512 Spektren -> ergebnisse/netz_0.pt
    python training.py --seed 1        anderer Startwert -> ergebnisse/netz_1.pt
    python training.py --schritte 200 --ausgabe probe     kurzer Probelauf

Ein abgebrochener Lauf macht beim nächsten Start mit demselben Befehl am letzten Zwischenstand weiter.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from netz import SpektrenNetz, vorhersage
from simulator import KLASSEN, MESSZEIT, Simulator, fb

HIER = Path(__file__).resolve().parent


def validierung(laeufe=20):
    """Derselbe Validierungssatz wie in rfa-partikel (Startwert 2), mit dem Original-Simulator erzeugt."""
    return fb.datensatz(fb.Foerderband(), laeufe, MESSZEIT, seed=2)


def speichern(inhalt, pfad):
    """Erst daneben schreiben, dann umbenennen: ein Abbruch hinterlässt keine halbe Datei."""
    neben = pfad.with_suffix(".neu")
    torch.save(inhalt, neben)
    os.replace(neben, pfad)


def trainiere(seed=0, schritte=12_000, batch=512, lr=2e-3, geraet=None, ausgabe=HIER / "ergebnisse",
              val_laeufe=20, alle=1000):
    geraet = geraet or ("cuda" if torch.cuda.is_available() else "cpu")
    ausgabe = Path(ausgabe)
    ausgabe.mkdir(parents=True, exist_ok=True)
    einstellung = dict(seed=seed, schritte=schritte, batch=batch, lr=lr)
    torch.manual_seed(seed)
    netz = SpektrenNetz(len(KLASSEN)).to(geraet)
    opt = torch.optim.AdamW(netz.parameters(), lr=lr, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=schritte)
    quelle = Simulator(geraet, seed=1000 + seed)
    verlust = nn.CrossEntropyLoss()
    val = validierung(val_laeufe)
    start, verlauf = 0, []

    stand = ausgabe / f"zwischenstand_{seed}.pt"
    if stand.exists():
        s = torch.load(stand, map_location=geraet, weights_only=True)
        if s["einstellung"] != einstellung:
            raise SystemExit(f"{stand} gehört zu einem Lauf mit {s['einstellung']}. Bitte löschen oder verschieben.")
        netz.load_state_dict(s["netz"])
        opt.load_state_dict(s["opt"])
        plan.load_state_dict(s["plan"])
        quelle.zufall.set_state(s["zufall"].cpu())
        start, verlauf = s["schritt"], s["verlauf"]
        print(f"Weiter bei Schritt {start}", flush=True)

    print(f"Startwert {seed}: {sum(p.numel() for p in netz.parameters()):,} Parameter auf {geraet}", flush=True)
    summe, seit, uhr = torch.zeros((), device=geraet), 0, time.time()
    for schritt in range(start + 1, schritte + 1):
        netz.train()
        x, y = quelle.stapel(batch)
        opt.zero_grad(set_to_none=True)
        l = verlust(netz(x), y)
        l.backward()
        opt.step()
        plan.step()
        summe += l.detach()
        seit += 1
        if schritt % alle == 0 or schritt == schritte:
            mittel = summe.item() / seit
            if not mittel < 100:                         # fängt auch NaN
                raise SystemExit(f"Training divergiert: Verlust {mittel} bei Schritt {schritt}")
            tempo = seit * batch / (time.time() - uhr)
            genau = float((vorhersage(netz, val["spektrum"]).argmax(1) == val["klasse"]).mean())
            verlauf.append(dict(schritt=schritt, train=mittel, val_genauigkeit=genau, spektren_pro_s=tempo))
            print(f"{schritt:>6}/{schritte}  Verlust {mittel:.4f}  Validierung {genau:.3f}  {tempo:,.0f} Spektren/s  "
                  f"noch {(schritte - schritt) * batch / tempo / 60:.0f} min", flush=True)
            speichern(dict(einstellung=einstellung, schritt=schritt, verlauf=verlauf, netz=netz.state_dict(),
                           opt=opt.state_dict(), plan=plan.state_dict(), zufall=quelle.zufall.get_state()), stand)
            summe.zero_()
            seit, uhr = 0, time.time()
    speichern(netz.state_dict(), ausgabe / f"netz_{seed}.pt")
    bericht = dict(einstellung, geraet=str(torch.cuda.get_device_name() if geraet == "cuda" else geraet),
                   torch=torch.__version__, verlauf=verlauf)
    (ausgabe / f"training_{seed}.json").write_text(json.dumps(bericht, indent=1), encoding="utf-8")
    stand.unlink()                                       # fertig, der Zwischenstand wird nicht mehr gebraucht
    return netz


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Trainiert das Netz auf simulierten Spektren.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--schritte", type=int, default=12_000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--geraet", choices=["cuda", "cpu"], help="sonst cuda, wenn vorhanden")
    p.add_argument("--ausgabe", default=HIER / "ergebnisse")
    p.add_argument("--alle", type=int, default=1000, help="Schritte zwischen Validierung und Zwischenstand")
    trainiere(**vars(p.parse_args()))
