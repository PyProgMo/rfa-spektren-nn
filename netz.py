"""Das Netz: ein 1D-ResNet, das aus einem Spektrum die Materialklasse bestimmt."""
import torch
from torch import nn

if torch.version.hip:
    # MIOpen stürzt auf der Radeon VII (gfx906) bei Faltungen ab. PyTorch rechnet sie dann über Matrixprodukte.
    torch.backends.cudnn.enabled = False


class Block(nn.Module):
    """Zwei Faltungen mit Abkürzung. schritt=2 halbiert die Länge."""

    def __init__(self, ein, aus, schritt=1, kern=7):
        super().__init__()
        self.weg = nn.Sequential(
            nn.Conv1d(ein, aus, kern, schritt, kern // 2, bias=False), nn.BatchNorm1d(aus), nn.ReLU(),
            nn.Conv1d(aus, aus, kern, 1, kern // 2, bias=False), nn.BatchNorm1d(aus))
        self.kurz = nn.Identity() if ein == aus and schritt == 1 else nn.Sequential(
            nn.Conv1d(ein, aus, 1, schritt, bias=False), nn.BatchNorm1d(aus))

    def forward(self, x):
        return torch.relu(self.weg(x) + self.kurz(x))


class SpektrenNetz(nn.Module):
    """Eingabe: Zählungen [n, 1024]. Ausgabe: Logits [n, Klassen].

    Am Ende steht Flatten statt Global Pooling: Die Lage eines Peaks verrät das Element.
    """

    def __init__(self, n_klassen):
        super().__init__()
        self.merkmale = nn.Sequential(
            nn.Conv1d(1, 32, 9, 2, 4, bias=False), nn.BatchNorm1d(32), nn.ReLU(),     # Länge 512
            Block(32, 32), Block(32, 64, 2), Block(64, 64),                           # 256
            Block(64, 128, 2), Block(128, 128, 2),                                     # 64
            nn.Conv1d(128, 32, 1), nn.ReLU())
        self.kopf = nn.Sequential(nn.Flatten(), nn.Linear(32 * 64, 128), nn.ReLU(), nn.Linear(128, n_klassen))

    def forward(self, zaehlungen):
        # Wurzel: Poisson-Rauschen wird in allen Kanälen etwa gleich groß
        return self.kopf(self.merkmale(torch.sqrt(zaehlungen)[:, None]))


@torch.no_grad()
def vorhersage(netz, spektren, block=1000):
    """Wahrscheinlichkeiten [n, Klassen] als numpy-Array."""
    netz.eval()
    geraet = next(netz.parameters()).device
    teile = [netz(torch.as_tensor(b).to(geraet)).softmax(1).cpu() for b in torch.as_tensor(spektren).split(block)]
    return torch.cat(teile).numpy()
