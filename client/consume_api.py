"""Cliente que CONSUME la API de Wine Quality (fase de despliegue de CRISP-DM).

Con la API levantada (uvicorn app.main:app) ejecutar:
    python -m client.consume_api
    python -m client.consume_api --base-url http://127.0.0.1:8000 --n 200

Hace 5 consumos: GET /health, GET /model/info, POST /predict, POST /predict/batch y una
petición inválida (422). El lote se arma con filas reales de data/processed/wine_v3.csv y
se compara la predicción de la API contra la calidad real.
"""
from __future__ import annotations

import argparse
import sys

import httpx
import pandas as pd

from app.examples import EXAMPLES
from src.data_version import resolve
from src.features import FEATURES, TARGET


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=100, help="filas para el consumo en lote")
    args = ap.parse_args()

    try:
        with httpx.Client(base_url=args.base_url, timeout=10) as api:
            print("1) GET /health")
            print("  ", api.get("/health").json())

            info = api.get("/model/info").json()
            print("2) GET /model/info")
            print(f"   modelo={info['model_version']}  datos={info['data']['version']}  "
                  f"sha256={info['data']['sha256'][:12]}  accuracy={info['metrics']['accuracy']}")

            vino = next(e["features"] for e in EXAMPLES if e["name"] == "Blanco · calidad alta")
            print("3) POST /predict", vino)
            r = api.post("/predict", json=vino).json()
            print(f"   calidad={r['quality_class']}  probabilidades={r['probabilities']}")

            path, _ = resolve("v3")
            df = pd.read_csv(path).sample(args.n, random_state=42)
            items = df[FEATURES].to_dict(orient="records")
            print(f"4) POST /predict/batch ({len(items)} vinos reales de wine_v3)")
            preds = api.post("/predict/batch", json={"items": items}).json()["predictions"]
            hits = sum(p["quality_class"] == real for p, real in zip(preds, df[TARGET]))
            print(f"   aciertos: {hits}/{len(items)} ({hits / len(items):.1%})  (la muestra puede incluir filas de entrenamiento: "
                  "es una demo de consumo, no una métrica)")

            bad = api.post("/predict", json={**vino, "alcohol": -1})
            print(f"5) POST /predict con dato inválido -> HTTP {bad.status_code} (validación Pydantic)")
    except httpx.ConnectError:
        print("No se pudo conectar. Levanta la API primero: uvicorn app.main:app", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
