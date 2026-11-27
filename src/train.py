"""Entrena el modelo y guarda artefacto + metadatos.

Uso:
    python -m src.train                    # usa la versión 'latest' (v3)
    python -m src.train --data-version v3
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_version import ROOT, resolve
from src.features import FEATURES, LABELS, SEED, TARGET, make_preprocessor

MODELS_DIR = ROOT / "models"


def build_model(n_estimators: int = 100) -> Pipeline:
    """Preprocesamiento + Random Forest en un solo objeto: la API recibe datos crudos."""
    return Pipeline(
        [
            ("prep", make_preprocessor(scale=False)),
            ("rf", RandomForestClassifier(n_estimators=n_estimators, random_state=SEED, n_jobs=1)),
        ]
    )


def split(df: pd.DataFrame):
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=SEED, stratify=df[TARGET])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-version", default="latest")
    parser.add_argument("--n-estimators", type=int, default=100)
    args = parser.parse_args()

    data_path, data_info = resolve(args.data_version)  # falla si el hash no coincide
    df = pd.read_csv(data_path)
    if TARGET not in df.columns:
        raise SystemExit(f"La versión {data_info['version']} no tiene la columna '{TARGET}'. Usa v3 (o posterior).")

    X_train, X_test, y_train, y_test = split(df)
    model = build_model(args.n_estimators).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    majority = y_train.value_counts().idxmax()

    metadata = {
        "model_version": f"rf-{data_info['version']}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "RandomForestClassifier",
        "params": {"n_estimators": args.n_estimators, "random_state": SEED, "test_size": 0.2},
        "features": FEATURES,
        "target": TARGET,
        "classes": LABELS,
        "data": data_info,
        "metrics": {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
            "baseline_accuracy": round(float((y_test == majority).mean()), 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
    }

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.joblib", compress=3)
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metadata["metrics"], indent=2))
    print(f"Modelo guardado en models/ (datos {data_info['version']}, sha256 {data_info['sha256'][:12]})")


if __name__ == "__main__":
    main()
