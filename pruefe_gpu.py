"""Rechnet die GPU richtig? Vergleicht Simulation und Training mit der CPU, unter 1 min. Fehler: Abbruch.

    python pruefe_gpu.py
"""
import copy
import time

import torch
from torch import nn

from netz import SpektrenNetz
from simulator import KLASSEN, Simulator

assert torch.cuda.is_available(), "PyTorch findet keine GPU"
print(torch.cuda.get_device_name(), "| PyTorch", torch.__version__, flush=True)

# 1. Simulation: dieselben Körner auf CPU und GPU
cpu = Simulator("cpu", seed=0)
gpu = Simulator("cuda", seed=0, band=cpu.band)
n = 256
klasse = torch.arange(n) % len(KLASSEN)
koerner = (cpu.zusammensetzung(klasse), cpu._gleich(n, 0.01, 0.3), cpu._gleich(n, 0.6, 1.4), cpu._gleich(n, 0.7, 1.3),
           cpu._gleich(n, 0.2, 3), cpu._normal(n, 0.05), cpu._gleich(n, 0.002, 0.05), cpu._normal(n, 0.001))
a, b = cpu.erwartet(*koerner), gpu.erwartet(*(k.cuda() for k in koerner)).cpu()
fehler = ((a - b).abs().sum(1) / a.sum(1)).max().item()
print(f"Simulation: größte Abweichung {fehler:.1e}", flush=True)
assert fehler < 1e-3

# 2. Zufallszahlen: Poisson muss Mittelwert und Varianz treffen
for lam in (0.05, 3.0, 40.0):
    z = torch.poisson(torch.full((2_000_000,), lam, device="cuda"), generator=gpu.zufall)
    assert abs(z.mean().item() / lam - 1) < 0.02 and abs(z.var().item() / lam - 1) < 0.02, lam
print("Poisson: ok", flush=True)

# 3. Netz: gleicher Verlust und gleiche Gradienten
torch.manual_seed(0)
netz_c = SpektrenNetz(len(KLASSEN))
netz_g = copy.deepcopy(netz_c).cuda()
x = torch.poisson(a)
verluste = []
for netz, geraet in ((netz_c, "cpu"), (netz_g, "cuda")):
    v = nn.functional.cross_entropy(netz(x.to(geraet)), klasse.to(geraet))
    v.backward()
    verluste.append(v.item())
g_c, g_g = (torch.cat([p.grad.flatten().cpu() for p in m.parameters()]) for m in (netz_c, netz_g))
fehler = ((g_c - g_g).norm() / g_c.norm()).item()
print(f"Netz: Verlust {verluste[0]:.5f} / {verluste[1]:.5f}, Abweichung der Gradienten {fehler:.1e}", flush=True)
assert abs(verluste[0] - verluste[1]) < 1e-3 and fehler < 1e-2

# 4. Tempo
opt = torch.optim.AdamW(netz_g.parameters())
for schritt in range(60):
    if schritt == 10:
        torch.cuda.synchronize()
        uhr = time.time()
    x, y = gpu.stapel(512)
    opt.zero_grad()
    nn.functional.cross_entropy(netz_g(x), y).backward()
    opt.step()
torch.cuda.synchronize()
tempo = 50 * 512 / (time.time() - uhr)
print(f"Tempo: {tempo:,.0f} Spektren/s, also {12_000 * 512 / tempo / 60:.0f} min je Startwert; "
      f"Speicher {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
