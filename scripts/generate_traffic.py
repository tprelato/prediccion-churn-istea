"""Generador de tráfico sintético contra la API (para demo de monitoreo).

Envía N requests a POST /predict con clientes aleatorios válidos (tomados del
dataset real) y un porcentaje de requests inválidos (para que el dashboard
muestre también la tasa de error 422). Pensado para poblar Prometheus/Grafana
durante la defensa del Final.

Uso:
    python -m scripts.generate_traffic                 # 100 requests a localhost:8000
    python -m scripts.generate_traffic --n 300 --sleep 0.1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn_sintetico.csv"
TARGET = "churn"


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera tráfico contra la API de churn.")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL de la API")
    parser.add_argument("--n", type=int, default=100, help="Cantidad de requests")
    parser.add_argument("--sleep", type=float, default=0.05, help="Pausa entre requests (s)")
    parser.add_argument("--error-rate", type=float, default=0.1,
                        help="Proporción de requests deliberadamente inválidos")
    args = parser.parse_args()

    df = pd.read_csv(DATA_PATH).drop(columns=[TARGET], errors="ignore")
    muestras = df.sample(n=args.n, replace=True, random_state=int(time.time()) % 10_000)

    ok = errores = fallos = 0
    for i, (_, fila) in enumerate(muestras.iterrows()):
        cliente = fila.to_dict()
        # Tipos nativos para JSON (numpy → int/float).
        cliente = {k: (v.item() if hasattr(v, "item") else v) for k, v in cliente.items()}

        if i % max(int(1 / args.error_rate), 1) == 0 and args.error_rate > 0:
            cliente["contract_type"] = "semanal"  # fuera de dominio → 422 esperado

        try:
            r = requests.post(f"{args.url}/predict", json={"cliente": cliente}, timeout=10)
            if r.status_code == 200:
                ok += 1
            else:
                errores += 1
        except requests.RequestException as exc:
            fallos += 1
            print(f"[{i}] error de conexión: {exc}")
        time.sleep(args.sleep)

    print(f"Listo: {ok} OK · {errores} con status != 200 (esperado por error-rate) · {fallos} sin conexión")


if __name__ == "__main__":
    main()
