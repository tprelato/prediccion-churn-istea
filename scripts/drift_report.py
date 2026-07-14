"""Monitoreo de datos/modelo con Evidently (Entrega Final, punto 10.1).

Compara el dataset de referencia (con el que se entrenó el modelo) contra un
lote de datos "de producción" y genera un reporte HTML de data drift + resumen
JSON con interpretación imprimible.

Como el proyecto es local y no hay tráfico productivo real, el lote de
producción se SIMULA en dos escenarios (decisión documentada en el informe):

  * baseline  -> muestra aleatoria del mismo dataset (esperado: SIN drift).
                Sirve de control: valida que la herramienta no alucina drift.
  * drift     -> la misma muestra con perturbaciones deliberadas que imitan un
                cambio de mercado (suba de precios, base más nueva, más
                contratos mensuales). Esperado: drift detectado en esas columnas.

Uso:
    python -m scripts.drift_report              # genera ambos escenarios
    python -m scripts.drift_report --rows 2000  # tamaño del lote simulado

Salidas (en reports/drift/):
    drift_report_baseline.html   reporte Evidently del escenario control
    drift_report_simulado.html   reporte Evidently del escenario con drift
    drift_summary.json           resumen máquina-legible de ambos escenarios
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn_sintetico.csv"
OUT_DIR = PROJECT_ROOT / "reports" / "drift"

TARGET = "churn"
SEED = 42


def load_reference() -> pd.DataFrame:
    """Dataset de referencia: el mismo con el que se entrenó el modelo."""
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns=[TARGET], errors="ignore")


def simulate_production(reference: pd.DataFrame, rows: int, with_drift: bool) -> pd.DataFrame:
    """Simula un lote de producción a partir de la referencia.

    Con `with_drift=True` aplica perturbaciones que imitan un escenario real:
      - aumento de tarifas del 25% (monthly_charge y total_charges),
      - base de clientes más nueva (tenure_months se acorta),
      - más reclamos (support_tickets +1 en la mitad de los casos),
      - migración comercial hacia contratos mensuales.
    """
    rng = np.random.default_rng(SEED)
    lote = reference.sample(n=rows, random_state=SEED).reset_index(drop=True)

    if not with_drift:
        return lote

    lote["monthly_charge"] = lote["monthly_charge"] * 1.25
    lote["total_charges"] = lote["total_charges"] * 1.25
    lote["tenure_months"] = (lote["tenure_months"] * 0.6).round().astype(int)
    mask = rng.random(len(lote)) < 0.5
    lote.loc[mask, "support_tickets"] = lote.loc[mask, "support_tickets"] + 1
    # 40% de los contratos no-mensuales pasa a mensual (cambio de mix comercial).
    no_mensual = lote["contract_type"] != "mensual"
    cambia = no_mensual & (rng.random(len(lote)) < 0.4)
    lote.loc[cambia, "contract_type"] = "mensual"
    return lote


def run_report(reference: pd.DataFrame, current: pd.DataFrame, out_html: Path) -> dict:
    """Corre el DataDriftPreset de Evidently y devuelve un resumen dict."""
    report = Report([DataDriftPreset()])
    snapshot = report.run(current_data=current, reference_data=reference)
    snapshot.save_html(str(out_html))

    # Extraer conteo de columnas drifteadas del resultado del preset
    # (estructura JSON de Evidently 0.7: cada métrica trae 'metric_name' tipo
    # "ValueDrift(column=X,method=...,threshold=0.1)" y 'value' con el score).
    resumen = {"columnas_con_drift": [], "n_columnas": len(reference.columns)}
    data = json.loads(snapshot.json())
    for metric in data.get("metrics", []):
        name = str(metric.get("metric_name", ""))
        value = metric.get("value")
        if isinstance(value, dict) and name.startswith("DriftedColumnsCount"):
            resumen["n_drifteadas"] = value.get("count")
            resumen["proporcion_drifteada"] = value.get("share")
        elif name.startswith("ValueDrift"):
            params = dict(
                p.split("=", 1) for p in name.split("(", 1)[1].rstrip(")").split(",")
                if "=" in p
            )
            col = params.get("column", "?")
            threshold = float(params.get("threshold", 0.1))
            score = value.get("value") if isinstance(value, dict) else value
            resumen.setdefault("scores", {})[col] = score
            if isinstance(score, (int, float)) and score > threshold:
                resumen["columnas_con_drift"].append(col)
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera reportes de drift con Evidently.")
    parser.add_argument("--rows", type=int, default=1500, help="Filas del lote simulado")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference = load_reference()

    resultados = {}
    for escenario, with_drift in [("baseline", False), ("simulado", True)]:
        current = simulate_production(reference, rows=args.rows, with_drift=with_drift)
        out_html = OUT_DIR / f"drift_report_{escenario}.html"
        resumen = run_report(reference, current, out_html)
        resultados[escenario] = resumen
        print(f"[{escenario}] reporte -> {out_html}")
        if "n_drifteadas" in resumen:
            print(
                f"[{escenario}] columnas con drift: {resumen['n_drifteadas']}"
                f"/{resumen['n_columnas']} (proporción={resumen.get('proporcion_drifteada')})"
            )

    summary_path = OUT_DIR / "drift_summary.json"
    summary_path.write_text(json.dumps(resultados, indent=2, default=str), encoding="utf-8")
    print(f"\nResumen JSON -> {summary_path}")

    # Interpretación operativa (criterio 10.1: señales -> acciones correctivas).
    n_drift = resultados.get("simulado", {}).get("n_drifteadas") or 0
    print("\n--- Interpretación ---")
    print("baseline : no se espera drift; si apareciera, revisar la simulación o umbrales.")
    print(f"simulado : {n_drift} columnas drifteadas. Señal de acción: si la proporción")
    print("           supera 0.3 sostenida en lotes reales -> evaluar retraining del modelo")
    print("           y revisar calidad de datos aguas arriba (tarifas, mix de contratos).")


if __name__ == "__main__":
    main()
