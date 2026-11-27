import json
from functools import cache

import pandas as pd
from fastapi.testclient import TestClient

import app.main as main
import src.analysis as analysis
from src.analysis import analyze, boxplot_by_class, outlier_report, tune_random_forest
from src.features import LABELS, NUMERIC, TARGET
from src.data_version import resolve


@cache
def _result():
    path, _ = resolve("v3")
    return analyze(pd.read_csv(path), tune=False)  # el ajuste se prueba aparte, con una malla pequeña


def test_analisis_compara_6_modelos_y_matriz_de_confusion():
    r = _result()
    assert len(r["cv_comparison"]) == 6
    cm = r["random_forest"]["confusion_matrix"]
    assert len(cm) == 3 and sum(sum(row) for row in cm) == 1064  # 20 % de 5 320
    assert r["eda"]["n_rows"] == 5320
    assert r["cv_comparison"][0]["cv_mean"] > r["baseline_accuracy"]


def test_duplicados_inflan_la_metrica():
    d = _result()["duplicates_effect"]
    assert d["v1_con_duplicados"]["rows"] == 6497 and d["v2_sin_duplicados"]["rows"] == 5320
    assert d["v1_con_duplicados"]["accuracy"] > d["v2_sin_duplicados"]["accuracy"]


def test_endpoint_analysis(tmp_path, monkeypatch):
    f = tmp_path / "analysis.json"
    f.write_text(json.dumps(_result()), encoding="utf-8")
    monkeypatch.setattr(main, "ANALYSIS_PATH", f)
    with TestClient(main.app) as c:
        assert "cv_comparison" in c.get("/analysis").json()


def _v3() -> pd.DataFrame:
    path, _ = resolve("v3")
    return pd.read_csv(path)


def test_atipicos_se_detectan_pero_no_se_tratan():
    df = _v3()
    antes = df.copy()
    rep = outlier_report(df)
    assert set(rep) == set(NUMERIC)
    assert rep["residual_sugar"]["max"] == 65.8 and rep["residual_sugar"]["n_high"] > 0  # el atípico conocido
    for r in rep.values():
        assert r["n_outliers"] == r["n_low"] + r["n_high"]
        assert r["pct_outliers"] == round(100 * r["n_outliers"] / len(df), 2)
    assert sum(r["n_outliers"] for r in rep.values()) > 0
    pd.testing.assert_frame_equal(df, antes)  # detectar no modifica ni elimina filas (tratarlos = v4)


def test_boxplot_por_clase_es_coherente():
    df = _v3()
    bp = boxplot_by_class(df)
    for col in NUMERIC:
        assert sum(bp[col][c]["n"] for c in LABELS) == len(df)
        for c in LABELS:
            b = bp[col][c]
            assert b["whisker_low"] <= b["q1"] <= b["median"] <= b["q3"] <= b["whisker_high"]
            assert b["n_outliers"] == len(b["outliers"])
            assert all(v < b["whisker_low"] or v > b["whisker_high"] for v in b["outliers"])


def test_ajuste_de_hiperparametros_usa_solo_el_entrenamiento(monkeypatch):
    vistos = []

    class Espia(analysis.GridSearchCV):
        def fit(self, X, y=None, **kw):
            vistos.append(len(X))
            return super().fit(X, y, **kw)

    monkeypatch.setattr(analysis, "GridSearchCV", Espia)
    grid = {"rf__n_estimators": [20, 40], "rf__max_depth": [None, 8]}
    t = tune_random_forest(_v3(), grid)
    assert vistos == [4256]  # 80 % de 5 320: el test (1 064) nunca entra a la búsqueda
    assert t["n_combinations"] == 4
    assert set(t["best_params"]) == {"n_estimators", "max_depth"}
    assert t["best_params"]["n_estimators"] in (20, 40)
    for k in ("default_test", "tuned_test"):
        assert 0 < t[k]["accuracy"] < 1 and 0 < t[k]["f1_macro"] < 1


def test_reporte_entregado_incluye_atipicos_y_ajuste():
    rep = json.loads((main.ANALYSIS_PATH).read_text(encoding="utf-8"))
    assert set(rep["eda"]["outliers"]) == set(NUMERIC) and set(rep["eda"]["boxplot_by_class"]) == set(NUMERIC)
    t = rep["tuning"]
    assert t["n_combinations"] == 36 and t["refit_metric"] == "f1_macro"
    assert {"default_test", "tuned_test", "best_params", "best_cv"} <= set(t)
