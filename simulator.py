"""Der Simulator aus rfa-partikel, neu geschrieben in PyTorch: erzeugt Spektren stapelweise auf der GPU.

Physik, Klassen und Annahmen kommen unverändert aus dem Submodul simulation/ (physik.py, foerderband.py).
Hier wird nur anders gerechnet: viele Körner auf einmal, in float32, auf beliebigem Gerät. Dass beide
Fassungen dasselbe liefern, prüft test_simulator.py.

Ein Unterschied: Die Körner eines Stapels liegen auf einem Ring statt auf einem Bandstück mit zwei Enden,
und jedes Korn bekommt seine eigene Messzeit. So ist jeder Stapel für das Training gut durchmischt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "simulation"))
import foerderband as fb   # noqa: E402
import physik as ph        # noqa: E402

KLASSEN = fb.KLASSEN
MESSZEIT = (0.002, 0.05)          # s, wie MESSZEIT_TRAINING in simulation/main.py
NACHBARN = 3                      # je Seite, wie in foerderband.lauf()


class Simulator:
    """Erzeugt Stapel (Spektren, Klassen). Gleicher Startwert und gleiches Gerät: gleiche Daten."""

    def __init__(self, geraet="cpu", seed=0, band=None):
        self.geraet = torch.device(geraet)
        self.zufall = torch.Generator(self.geraet).manual_seed(seed)
        self.band = band or fb.Foerderband()
        anlage = self.band.anlage
        t = self._tensor
        self.dichte = t(ph.DICHTE)
        self.n_ein = t(anlage.n_ein)
        self.mu_ein, self.mu_inc = t(anlage.mu_ein), t(anlage.mu_inc)
        self.s_coh, self.s_inc = t(anlage.s_coh), t(anlage.s_inc)
        self.r_coh, self.r_inc = t(anlage.r_coh), t(anlage.r_inc)
        # alle Linien aller Elemente hintereinander: [Linie, ...]
        self.linie_element = torch.tensor([i for i, e_l, *_ in anlage.linien for _ in e_l], device=self.geraet)
        self.ausbeute = t(np.concatenate([l[2] for l in anlage.linien]))
        self.mu_linie = t(np.concatenate([l[3] for l in anlage.linien], axis=1))
        self.antwort = t(np.concatenate([l[4] for l in anlage.linien]))
        self.untergrund = t(self.band.untergrund)
        # Klasse -> ihre beiden Elemente. Bei reinen Metallen zweimal dasselbe.
        paare = [(k.split("-") * 2)[:2] if k != "NdFeB" else ["Nd", "Fe"] for k in KLASSEN]
        self.paare = torch.tensor([[ph.ELEMENTE.index(e) for e in p] for p in paare], device=self.geraet)

    def _tensor(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.geraet)

    def _gleich(self, n, a, b):
        return a + (b - a) * torch.rand(n, device=self.geraet, generator=self.zufall)

    def _normal(self, n, sigma):
        return sigma * torch.randn(n, device=self.geraet, generator=self.zufall)

    # --- Physik, Schritt für Schritt wie im Original ---------------------------------------
    @staticmethod
    def _tiefe(chi, belegung):
        return -torch.expm1(-chi * belegung) / chi

    def korn(self, anteile, dicke, flaeche):
        """Wie Roentgenanlage.korn(): erwartetes Spektrum je Korn [n, Kanal]."""
        belegung = (dicke / (anteile / self.dichte).sum(1))[:, None]
        mu_rein = anteile @ self.mu_ein
        chi = (mu_rein[:, None] + (anteile @ self.mu_linie)[:, :, None]) / ph.SIN_WINKEL
        intensitaet = (self._tiefe(chi, belegung[:, None]) * (self.n_ein * self.ausbeute)).sum(2)
        spektrum = (anteile[:, self.linie_element] * intensitaet) @ self.antwort
        t_coh = self._tiefe(2 * mu_rein / ph.SIN_WINKEL, belegung)
        t_inc = self._tiefe((mu_rein + anteile @ self.mu_inc) / ph.SIN_WINKEL, belegung)
        spektrum += (t_coh * (anteile @ self.s_coh) * self.n_ein) @ self.r_coh
        spektrum += (t_inc * (anteile @ self.s_inc) * self.n_ein) @ self.r_inc
        return spektrum * flaeche[:, None]

    def _strahlgewicht(self, dx, y):
        s, l = fb.SIGMA, fb.MESSFENSTER
        a, b = (dx - l / 2) / s, (dx + l / 2) / s
        laengs = s * np.sqrt(np.pi / 2) * (torch.erf(b / 2**0.5) - torch.erf(a / 2**0.5)) / l
        return laengs * torch.exp(-0.5 * (y / s) ** 2)

    def _detektor(self, rate, messzeit, drift):
        """Wie Foerderband._detektor(): Drift der Energieskala, Pile-up, Totzeit."""
        n = ph.N_KANAL
        ort = torch.arange(n, device=self.geraet) * (1 + drift[:, None]) + ph.KANAL_E[0] / ph.DE * drift[:, None]
        ort = ort.clamp(0, n - 1)
        links = ort.floor().long().clamp(max=n - 2)
        rate = torch.lerp(rate.gather(1, links), rate.gather(1, links + 1), ort - links)
        gesamt = rate.sum(1, keepdim=True)
        p = -torch.expm1(-gesamt * fb.PULSAUFLOESUNG)
        f = torch.fft.rfft(rate / gesamt, 2 * n)
        summe = torch.fft.irfft(f * f, 2 * n).clamp(min=0) * gesamt
        schritt = int(round(ph.E0 / ph.DE))
        pile = torch.nn.functional.pad(summe[:, :n - schritt], (schritt, 0))
        return ((1 - p) * rate + p / 2 * pile) * torch.exp(-gesamt * fb.TOTZEIT) * messzeit[:, None]

    def erwartet(self, anteile, d, form_d, form_f, luecke, y, messzeit, drift):
        """Erwartete Zählungen für feste Körner. luecke[i]: Abstand (cm) von Korn i zum nächsten, das letzte
        Korn grenzt wieder an das erste."""
        rate = self.korn(anteile, 2 / 3 * d * form_d, np.pi / 4 * d**2 * form_f) * self.band.skala
        summe = self.untergrund + self._strahlgewicht(torch.zeros_like(y), y)[:, None] * rate
        weg = torch.zeros_like(d)
        for k in range(1, NACHBARN + 1):
            weg = weg + luecke.roll(1 - k)               # Weg vom Korn i zum Korn i + k
            summe += self._strahlgewicht(weg, y.roll(-k))[:, None] * rate.roll(-k, 0)
            summe += self._strahlgewicht(weg.roll(k), y.roll(k))[:, None] * rate.roll(k, 0)
        return self._detektor(summe, messzeit, drift)

    # --- Zufällige Körner --------------------------------------------------------------------
    def zusammensetzung(self, klasse):
        """Wie foerderband.zusammensetzung(), für viele Körner."""
        n = len(klasse)
        a = self._gleich(n, 0.10, 0.90)
        magnet = klasse == KLASSEN.index("NdFeB")
        a = torch.where(magnet, self._gleich(n, 0.27, 0.33), a)
        bor = 0.01 * magnet
        w = torch.zeros(n, len(ph.ELEMENTE), device=self.geraet)
        w.scatter_add_(1, self.paare[klasse], torch.stack([a, 1 - a - bor], 1))
        w[:, ph.ELEMENTE.index("B")] += bor
        return w

    @torch.no_grad()
    def stapel(self, n, messzeit=MESSZEIT):
        """n Körner: gemessene Spektren [n, Kanal] und Klassen [n]. messzeit: feste Zahl oder (min, max) in s."""
        klasse = torch.randint(len(KLASSEN), (n,), device=self.geraet, generator=self.zufall)
        d = torch.exp(self._gleich(n, np.log(fb.KORN_MIN), np.log(fb.KORN_MAX)))
        frei = -self.band.abstand * torch.log1p(-self._gleich(n, 0, 1))
        grenzen = (messzeit, messzeit) if np.isscalar(messzeit) else messzeit
        erwartet = self.erwartet(
            self.zusammensetzung(klasse), d, self._gleich(n, 0.6, 1.4), self._gleich(n, 0.7, 1.3),
            (d + d.roll(-1)) / 2 + frei, self._normal(n, fb.QUERVERSATZ),
            torch.exp(self._gleich(n, *np.log(grenzen))), self._normal(n, fb.DRIFT))
        return torch.poisson(erwartet, generator=self.zufall), klasse
