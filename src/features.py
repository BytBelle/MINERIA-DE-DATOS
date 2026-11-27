"""Definición única de variables, clases y preprocesamiento (compartida por train, análisis y API)."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "ph",
    "sulphates",
    "alcohol",
]
CATEGORICAL = ["wine_type"]  # "red" | "white"
FEATURES = NUMERIC + CATEGORICAL
TARGET = "quality_label"
LABELS = ["baja", "media", "alta"]  # orden natural (de peor a mejor)
SEED = 42


def quality_label(q: int) -> str:
    """Agrupa la nota original (3-9) en 3 clases.

    Con las 7 notas originales las clases extremas casi no tienen datos (la nota 9 tiene 5 vinos),
    por eso se agrupan: baja (<=5), media (6) y alta (>=7).
    """
    return "baja" if q <= 5 else "media" if q == 6 else "alta"


def make_preprocessor(scale: bool) -> ColumnTransformer:
    """One-hot para el tipo de vino; estandariza las numéricas solo si el modelo lo necesita."""
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", NUMERIC),
            ("cat", OneHotEncoder(), CATEGORICAL),
        ]
    )
