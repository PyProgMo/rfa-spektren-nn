"""Prüft, dass der PyTorch-Simulator dasselbe rechnet wie das Original. Start: pytest (oder python test_simulator.py)."""
import numpy as np
import pytest
import torch

import simulator as si
from simulator import fb, ph

BAND = fb.Foerderband()


class Mitschrift:
    """Zufallsgenerator, der sich merkt, was er geliefert hat."""

    def __init__(self, seed):
        self.rng, self.gezogen = np.random.default_rng(seed), []

    def __getattr__(self, name):
        def zieh(*a, **k):
            wert = getattr(self.rng, name)(*a, **k)
            self.gezogen.append((name, wert))
            return wert
        return zieh

    def felder(self, name):
        return [w for n, w in self.gezogen if n == name and np.ndim(w) == 1]


@pytest.mark.parametrize("messzeit", [0.002, 0.050])
def test_gleiche_koerner_gleiche_spektren(messzeit):
    """Dieselben Körner an denselben Orten: Beide Fassungen müssen dieselben Zählungen erwarten."""
    rng = Mitschrift(7)
    soll = BAND.lauf(200, messzeit, rng, rauschen=False)
    ln_d, form_f, form_d = rng.felder("uniform")
    y, drift = rng.felder("normal")
    d = np.exp(ln_d)
    # Die Lücke zurück zum ersten Korn ist riesig, damit der Ring dem offenen Bandstück entspricht
    luecke = np.r_[(d[1:] + d[:-1]) / 2 + rng.felder("exponential")[0], 1e4]
    sim = si.Simulator(band=BAND)
    werte = (soll["anteile"], d, form_d, form_f, luecke, y, np.full(200, messzeit), drift)
    ist = sim.erwartet(*map(sim._tensor, werte)).numpy()
    assert np.allclose(ist.sum(1), soll["spektrum"].sum(1), rtol=1e-3)
    assert np.abs(ist - soll["spektrum"]).max() < 2e-3 * soll["spektrum"].max()
    fehler = np.abs(ist - soll["spektrum"]).sum(1) / soll["spektrum"].sum(1)
    assert fehler.max() < 2e-3, fehler.max()


def test_zusammensetzung():
    """Anteile je Klasse: Summe 1, dieselben Elemente und dieselben Grenzen wie im Original."""
    sim, rng = si.Simulator(band=BAND), np.random.default_rng(0)
    for k, name in enumerate(si.KLASSEN):
        ist = sim.zusammensetzung(torch.full((4000,), k)).numpy()
        soll = np.array([fb.zusammensetzung(name, rng) for _ in range(4000)])
        assert np.allclose(ist.sum(1), 1)
        assert np.allclose(ist.mean(0), soll.mean(0), atol=0.02), name
        assert np.allclose(ist.min(0), soll.min(0), atol=0.01) and np.allclose(ist.max(0), soll.max(0), atol=0.01), name


def test_gleiche_statistik():
    """Die mittlere Zählung je Klasse stimmt mit dem Original überein (zufällige Körner, 10 ms)."""
    alt = fb.datensatz(BAND, 16, 0.010, seed=11)
    x, y = si.Simulator(seed=11, band=BAND).stapel(8000, 0.010)
    x, y = np.log(x.sum(1).numpy()), y.numpy()
    a = np.log(alt["spektrum"].sum(1))
    for k, name in enumerate(si.KLASSEN):
        u, v = a[alt["klasse"] == k], x[y == k]
        fehler = np.hypot(u.std() / len(u)**0.5, v.std() / len(v)**0.5)
        assert abs(u.mean() - v.mean()) < 4.5 * fehler, name


def test_altes_cnn_erkennt_neue_spektren():
    """Das CNN aus rfa-partikel (64,2 % bei 10 ms) muss auf den neuen Spektren genauso gut sein."""
    import modelle as mo
    cnn = mo.SpektrenCNN(len(si.KLASSEN))
    cnn.load_state_dict(torch.load(si.Path(fb.__file__).parent / "ergebnisse/cnn.pt", map_location="cpu"))
    x, y = si.Simulator(seed=12, band=BAND).stapel(8000, 0.010)
    with torch.no_grad():
        treffer = (cnn.eval()(torch.sqrt(x)).argmax(1) == y).float().mean().item()
    assert abs(treffer - 0.6435) < 0.025, treffer


def test_startwert():
    """Gleicher Startwert, gleiche Daten. Anderer Startwert, andere Daten."""
    a, b, c = (si.Simulator(seed=s, band=BAND).stapel(64)[0] for s in (1, 1, 2))
    assert torch.equal(a, b) and not torch.equal(a, c)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
