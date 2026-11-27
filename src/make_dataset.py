"""Genera las versiones del dataset Wine Quality y las registra.

- v1: datos crudos. Unión de vino tinto (1 599) y blanco (4 898) con la columna `wine_type`
      y la nota original `quality` (3-9). 6 497 filas, tal como las publica UCI.
- v2: v1 sin filas duplicadas (hay muchas: en este dataset son vinos distintos medidos igual).
- v3: v2 listo para modelar. Se reemplaza `quality` por `quality_label` (baja / media / alta).

Uso:
    python -m src.make_dataset
"""
from __future__ import annotations

import pandas as pd

from src.data_version import ROOT, register
from src.features import NUMERIC, quality_label

SOURCE_DIR = ROOT / "data" / "raw" / "source"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_source() -> pd.DataFrame:
    frames = []
    for wine_type in ("red", "white"):
        df = pd.read_csv(SOURCE_DIR / f"winequality-{wine_type}.csv", sep=";")
        df.columns = [c.replace(" ", "_").lower() for c in df.columns]
        df["wine_type"] = wine_type
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df[NUMERIC + ["wine_type", "quality"]]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    v1_df = load_source()
    v1 = RAW_DIR / "wine_v1.csv"
    v1_df.to_csv(v1, index=False, lineterminator="\n")
    print("v1:", register("v1", v1, "Wine Quality crudo: tinto + blanco (UCI), nota 3-9"))

    v2_df = v1_df.drop_duplicates().reset_index(drop=True)
    v2 = PROCESSED_DIR / "wine_v2.csv"
    v2_df.to_csv(v2, index=False, lineterminator="\n")
    print("v2:", register("v2", v2, "Sin filas duplicadas"))

    v3_df = v2_df.assign(quality_label=v2_df["quality"].map(quality_label)).drop(columns="quality")
    v3 = PROCESSED_DIR / "wine_v3.csv"
    v3_df.to_csv(v3, index=False, lineterminator="\n")
    print("v3:", register("v3", v3, "Sin duplicados; nota agrupada en quality_label (baja/media/alta)"))


if __name__ == "__main__":
    main()
