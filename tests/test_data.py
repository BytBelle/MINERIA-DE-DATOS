"""Pruebas de los datos versionados: integridad, tamaños y que las versiones tengan sentido."""
import hashlib

import pandas as pd
import pytest

from src.data_version import resolve
from src.features import FEATURES, LABELS, TARGET, quality_label


def test_versiones_con_hash_valido():
    for v, rows in (("v1", 6497), ("v2", 5320), ("v3", 5320)):
        path, info = resolve(v)  # lanza error si el hash no coincide
        assert info["rows"] == rows
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]


def test_v1_es_el_dataset_original():
    df = pd.read_csv(resolve("v1")[0])
    assert df["wine_type"].value_counts().to_dict() == {"white": 4898, "red": 1599}
    assert df["quality"].between(3, 9).all() and df.duplicated().sum() == 1177


def test_v2_sin_duplicados_ni_nulos():
    df = pd.read_csv(resolve("v2")[0])
    assert df.duplicated().sum() == 0 and df.isna().sum().sum() == 0


def test_v3_listo_para_modelar():
    df = pd.read_csv(resolve("v3")[0])
    assert list(df.columns) == FEATURES + [TARGET]
    assert set(df[TARGET]) == set(LABELS)
    assert df[TARGET].value_counts().min() > 1000  # ninguna clase minúscula


@pytest.mark.parametrize("nota,clase", [(3, "baja"), (5, "baja"), (6, "media"), (7, "alta"), (9, "alta")])
def test_agrupacion_de_notas(nota, clase):
    assert quality_label(nota) == clase


def test_modificar_un_csv_se_detecta():
    import src.data_version as dv

    csv = dv.ROOT / "data" / "processed" / "wine_v2.csv"
    original = csv.read_bytes()
    try:
        csv.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="cambió"):
            dv.resolve("v2")
    finally:
        csv.write_bytes(original)
    assert dv.resolve("v2")  # restaurado
