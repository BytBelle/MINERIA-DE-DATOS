"""Análisis de minería de datos sobre el dataset versionado (fases 2 y 5 de CRISP-DM).

Genera reports/analysis.json con:
  - EDA: distribución de clases, media/desv. por clase y correlación de cada variable con la nota.
  - Valores atípicos: se DETECTAN con la regla de Tukey (1,5 x IQR) y se resumen por variable y por clase
    (datos para boxplots). NO se tratan: el tratamiento queda para la versión v4 de los datos.
  - Ajuste de hiperparámetros del Random Forest con GridSearchCV (5 folds, solo sobre el train) y
    comparación contra el modelo por defecto en el mismo test.
  - Efecto de los duplicados: el mismo modelo entrenado con v1 (con duplicados) y v2 (sin ellos).
  - Comparación de 6 algoritmos con validación cruzada estratificada (5 folds).
  - Random Forest en la misma partición de train.py: matriz de confusión,
    precisión/recall/F1 por clase e importancia de variables.

Uso:
    python -m src.analysis --data-version v3
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_version import ROOT, resolve
from src.features import FEATURES, LABELS, NUMERIC, SEED, TARGET, make_preprocessor, quality_label
from src.train import build_model, split

IQR_K = 1.5  # regla de Tukey: atípico = fuera de [Q1 - 1,5 IQR, Q3 + 1,5 IQR]

REPORT = ROOT / "reports" / "analysis.json"


def _pipe(model, scale: bool) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale)), ("model", model)])


def models() -> dict:
    return {
        "Regresión logística": _pipe(LogisticRegression(max_iter=2000), True),
        "KNN (k=5)": _pipe(KNeighborsClassifier(), True),
        "SVM (RBF)": _pipe(SVC(), True),
        "Árbol de decisión": _pipe(DecisionTreeClassifier(random_state=SEED), False),
        "Random Forest": _pipe(RandomForestClassifier(n_estimators=100, random_state=SEED), False),
        "Gradient Boosting": _pipe(GradientBoostingClassifier(random_state=SEED), False),
    }


def feature_importance(model: Pipeline) -> dict:
    """Importancia por variable original (suma las columnas one-hot de wine_type)."""
    names = model.named_steps["prep"].get_feature_names_out()
    imp: dict[str, float] = {}
    for name, v in zip(names, model.named_steps["rf"].feature_importances_):
        original = name.split("__", 1)[1]
        original = "wine_type" if original.startswith("wine_type_") else original
        imp[original] = imp.get(original, 0.0) + float(v)
    return {f: round(v, 4) for f, v in sorted(imp.items(), key=lambda t: -t[1])}


def _holdout(df: pd.DataFrame) -> dict:
    X_train, X_test, y_train, y_test = split(df)
    pred = build_model().fit(X_train, y_train).predict(X_test)
    return {
        "rows": len(df),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
    }


def duplicates_effect() -> dict | None:
    """Mismo modelo y misma semilla con v1 (duplicados) y v2 (sin ellos).

    Con duplicados, una misma fila puede caer en train y en test: el modelo "ya la vio" y la
    métrica sale inflada. Es la razón de peso para haber creado v2.
    """
    try:
        (p1, _), (p2, _) = resolve("v1"), resolve("v2")
    except KeyError:
        return None
    out = {}
    for name, path in (("v1_con_duplicados", p1), ("v2_sin_duplicados", p2)):
        df = pd.read_csv(path)
        df[TARGET] = df["quality"].map(quality_label)
        out[name] = _holdout(df)
    return out


def quality_correlation() -> dict | None:
    try:
        path, _ = resolve("v2")
    except KeyError:
        return None
    df = pd.read_csv(path)
    corr = df[NUMERIC].corrwith(df["quality"]).round(3)
    return dict(sorted(corr.items(), key=lambda t: -abs(t[1])))


def _r(x, nd: int = 5) -> float:
    return round(float(x), nd)


def _fences(s: pd.Series) -> tuple[float, float, float, float]:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1), float(q3), float(q1 - IQR_K * iqr), float(q3 + IQR_K * iqr)


def outlier_report(df: pd.DataFrame) -> dict:
    """Detecta (NO trata) los valores atípicos de cada variable con la regla de Tukey 1,5 x IQR.

    Las filas no se eliminan ni se modifican: la v3 conserva todos los valores. Tratarlos
    (recortar, transformar o eliminar) sería una versión nueva de los datos (v4).
    """
    out = {}
    for col in NUMERIC:
        s = df[col]
        q1, q3, lo, hi = _fences(s)
        n_low, n_high = int((s < lo).sum()), int((s > hi).sum())
        out[col] = {
            "q1": _r(q1), "q3": _r(q3), "lower_fence": _r(lo), "upper_fence": _r(hi),
            "min": _r(s.min()), "max": _r(s.max()),
            "n_low": n_low, "n_high": n_high, "n_outliers": n_low + n_high,
            "pct_outliers": _r(100 * (n_low + n_high) / len(s), 2),
        }
    return out


def boxplot_by_class(df: pd.DataFrame) -> dict:
    """Resumen de cinco números (bigotes de Tukey) + valores atípicos de cada variable por clase."""
    out: dict = {}
    for col in NUMERIC:
        out[col] = {}
        for c in LABELS:
            s = df.loc[df[TARGET] == c, col]
            q1, q3, lo, hi = _fences(s)
            inside, outside = s[(s >= lo) & (s <= hi)], s[(s < lo) | (s > hi)]
            out[col][c] = {
                "whisker_low": _r(inside.min()), "q1": _r(q1), "median": _r(s.median()),
                "q3": _r(q3), "whisker_high": _r(inside.max()),
                "n": int(len(s)), "n_outliers": int(len(outside)),
                "outliers": sorted(_r(v) for v in outside),
            }
    return out


TUNING_GRID = {
    "rf__n_estimators": [100, 300],
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_leaf": [1, 2, 4],
    "rf__max_features": ["sqrt", 0.5],
}
DEFAULT_RF = {"rf__n_estimators": 100, "rf__max_depth": None, "rf__min_samples_leaf": 1, "rf__max_features": "sqrt"}


def _short(params: dict) -> dict:
    return {k.removeprefix("rf__"): v for k, v in params.items()}


def tune_random_forest(df: pd.DataFrame, grid: dict | None = None) -> dict:
    """GridSearchCV del Random Forest (5 folds estratificados) usando SOLO el conjunto de entrenamiento.

    El test (20 %) no interviene en la búsqueda: solo se usa al final para comparar el modelo por
    defecto contra el ajustado, así la mejora no está inflada. Se optimiza F1 macro porque las
    clases están desbalanceadas (la clase alta es la más difícil).
    """
    grid = grid or TUNING_GRID
    X_train, X_test, y_train, y_test = split(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(
        build_model(), grid, cv=cv, scoring=["accuracy", "f1_macro"], refit="f1_macro", n_jobs=-1
    )
    gs.fit(X_train, y_train)

    def test_metrics(model: Pipeline) -> dict:
        pred = model.predict(X_test)
        return {
            "accuracy": _r(accuracy_score(y_test, pred), 4),
            "f1_macro": _r(f1_score(y_test, pred, average="macro"), 4),
        }

    res = gs.cv_results_
    ranked = sorted(range(len(res["params"])), key=lambda i: res["rank_test_f1_macro"][i])
    row = lambda i: {  # noqa: E731
        "params": _short(res["params"][i]),
        "cv_accuracy": _r(res["mean_test_accuracy"][i], 4),
        "cv_f1_macro": _r(res["mean_test_f1_macro"][i], 4),
    }
    default_idx = next((i for i, p in enumerate(res["params"]) if p == DEFAULT_RF), None)
    return {
        "method": "GridSearchCV, 5 folds estratificados, solo sobre el conjunto de entrenamiento",
        "refit_metric": "f1_macro",
        "grid": _short(grid),
        "n_combinations": len(res["params"]),
        "best_params": _short(gs.best_params_),
        "best_cv": row(gs.best_index_) | {"params": _short(gs.best_params_)},
        "default_cv": row(default_idx) if default_idx is not None else None,
        "default_test": test_metrics(build_model().fit(X_train, y_train)),
        "tuned_test": test_metrics(gs.best_estimator_),
        "top5": [row(i) for i in ranked[:5]],
    }


def analyze(df: pd.DataFrame, tune: bool = True) -> dict:
    by_class = df.groupby(TARGET)[NUMERIC]
    eda = {
        "n_rows": len(df),
        "class_counts": df[TARGET].value_counts().reindex(LABELS).to_dict(),
        "wine_type_counts": df["wine_type"].value_counts().to_dict(),
        "mean_by_class": by_class.mean().round(5).to_dict(orient="index"),
        "std_by_class": by_class.std().round(5).to_dict(orient="index"),
        "corr_with_quality": quality_correlation(),
        "outlier_rule": f"Tukey: fuera de [Q1 - {IQR_K} IQR, Q3 + {IQR_K} IQR]. Detectados, no tratados (queda para v4).",
        "outliers": outlier_report(df),
        "boxplot_by_class": boxplot_by_class(df),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    comparison = []
    for name, model in models().items():
        s = cross_validate(model, df[FEATURES], df[TARGET], cv=cv, scoring=["accuracy", "f1_macro"])
        comparison.append(
            {
                "model": name,
                "cv_mean": round(float(s["test_accuracy"].mean()), 4),
                "cv_std": round(float(s["test_accuracy"].std()), 4),
                "cv_f1_macro": round(float(s["test_f1_macro"].mean()), 4),
            }
        )
    comparison.sort(key=lambda r: -r["cv_mean"])

    X_train, X_test, y_train, y_test = split(df)
    rf = build_model().fit(X_train, y_train)
    pred = rf.predict(X_test)
    rep = classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "eda": eda,
        "duplicates_effect": duplicates_effect(),
        "baseline_accuracy": round(float(df[TARGET].value_counts(normalize=True).max()), 4),
        "cv_comparison": comparison,
        "tuning": tune_random_forest(df) if tune else None,
        "random_forest": {
            "classes": LABELS,
            "confusion_matrix": confusion_matrix(y_test, pred, labels=LABELS).tolist(),
            "per_class": {
                c: {k: round(float(rep[c][k]), 4) for k in ("precision", "recall", "f1-score")} | {"support": int(rep[c]["support"])}
                for c in LABELS
            },
            "feature_importance": feature_importance(rf),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", default="latest")
    ap.add_argument("--no-tune", action="store_true", help="omite el ajuste de hiperparámetros (GridSearchCV, unos minutos)")
    args = ap.parse_args()
    path, info = resolve(args.data_version)  # verifica el hash antes de analizar
    result = {"data": {"version": info["version"], "sha256": info["sha256"], "rows": info["rows"]}, **analyze(pd.read_csv(path), tune=not args.no_tune)}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Análisis guardado en reports/analysis.json (datos {info['version']})")
    print(f"  Línea base (clase mayoritaria): {result['baseline_accuracy']:.4f}")
    for r in result["cv_comparison"]:
        print(f"  {r['model']:<20} CV accuracy {r['cv_mean']:.4f} ± {r['cv_std']:.4f}   F1 macro {r['cv_f1_macro']:.4f}")
    top = sorted(result["eda"]["outliers"].items(), key=lambda t: -t[1]["pct_outliers"])[:3]
    print("  Atípicos (IQR 1,5; detectados, no tratados): " + ", ".join(f"{k} {v['pct_outliers']}%" for k, v in top))
    t = result["tuning"]
    if t:
        print(f"  Ajuste RF ({t['n_combinations']} combinaciones): {t['best_params']}")
        print(f"    test por defecto {t['default_test']} -> ajustado {t['tuned_test']}")
    if result["duplicates_effect"]:
        for k, v in result["duplicates_effect"].items():
            print(f"  {k:<20} {v['rows']} filas -> accuracy {v['accuracy']:.4f}")


if __name__ == "__main__":
    main()
