#!/usr/bin/env bash
# Alles auf der GPU: prüfen, drei Netze trainieren, auswerten. Nach einem Abbruch einfach neu starten.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PY=${PY:-$HOME/.venvs/rfa-spektren-nn/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONUNBUFFERED=1
"$PY" pruefe_gpu.py
for seed in 0 1 2; do
    [ -f "ergebnisse/netz_$seed.pt" ] || "$PY" training.py --geraet cuda --seed "$seed"
done
"$PY" auswertung.py
