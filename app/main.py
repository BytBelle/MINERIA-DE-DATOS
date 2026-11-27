"""API de predicción (despliegue mínimo con FastAPI).

Documentación interactiva:
    /docs    -> Swagger UI
    /redoc   -> ReDoc
    /scalar  -> Scalar API Reference
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from scalar_fastapi import get_scalar_api_reference

from app.examples import EXAMPLES
from app.schemas import BatchPrediction, BatchRequest, Health, Prediction, WineFeatures
from client.consume_external import WINE_TYPES, enrich, new_client

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
ANALYSIS_PATH = Path(__file__).resolve().parents[1] / "reports" / "analysis.json"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODELS_DIR / "model.joblib"
    if model_path.exists():
        state["model"] = joblib.load(model_path)
        state["metadata"] = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    yield
    state.clear()


app = FastAPI(
    title="Wine Quality API",
    description=(
        "Despliegue mínimo de un modelo de minería de datos: Random Forest que clasifica la calidad de un vino "
        "(baja / media / alta) a partir de 11 propiedades fisicoquímicas y su tipo (tinto o blanco). Dataset Wine Quality (UCI)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


def _model():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Modelo no cargado. Ejecuta: python -m src.train")
    return state["model"], state["metadata"]


def _predict(items: list[WineFeatures]) -> list[Prediction]:
    model, meta = _model()
    X = pd.DataFrame([i.model_dump() for i in items])[meta["features"]]
    probas = model.predict_proba(X)
    out = []
    for row in probas:
        by_class = dict(zip(model.classes_, row))
        probs = {c: round(float(by_class[c]), 4) for c in meta["classes"]}  # orden natural: baja, media, alta
        out.append(Prediction(quality_class=max(probs, key=probs.get), probabilities=probs, model_version=meta["model_version"]))
    return out


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app")


@app.get("/app", include_in_schema=False)
def web_app():
    """Interfaz web de la aplicación (HTML estático que consume esta misma API)."""
    return FileResponse(STATIC_DIR / "index.html")


def _external(wine_type: str) -> dict:
    with new_client() as client:
        return enrich(client, wine_type)


@app.get("/wine-type/{wine_type}", tags=["APIs externas"])
def wine_type_info(wine_type: str):
    """Consume APIs externas: GBIF (taxonomía de la uva Vitis vinifera) y Wikipedia (el tipo de vino)."""
    if wine_type not in WINE_TYPES:
        raise HTTPException(status_code=404, detail=f"Tipo de vino desconocido: {wine_type}. Usa: {list(WINE_TYPES)}")
    return _external(wine_type)


@app.get("/examples", tags=["Modelo"])
def examples():
    """Vinos reales del conjunto de prueba, listos para probar en /predict."""
    return EXAMPLES


@app.get("/scalar", include_in_schema=False)
def scalar_docs():
    return get_scalar_api_reference(openapi_url=app.openapi_url, title=app.title)


@app.get("/health", response_model=Health, tags=["Sistema"])
def health():
    return Health(status="ok", model_loaded="model" in state)


@app.get("/model/info", tags=["Modelo"])
def model_info():
    """Metadatos del modelo: versión, versión de datos (hash), métricas y entorno."""
    _, meta = _model()
    return meta


@app.get("/analysis", tags=["Modelo"])
def analysis():
    """Resultados del análisis de minería de datos: EDA, comparación de modelos con CV y matriz de confusión."""
    if not ANALYSIS_PATH.exists():
        raise HTTPException(status_code=404, detail="Falta el análisis. Ejecuta: python -m src.analysis")
    return json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))


@app.post("/predict", response_model=Prediction, tags=["Predicción"])
def predict(features: WineFeatures):
    """Predice la clase de calidad (baja / media / alta) de un vino."""
    return _predict([features])[0]


@app.post("/predict/batch", response_model=BatchPrediction, tags=["Predicción"])
def predict_batch(req: BatchRequest):
    """Predice varios vinos en una sola llamada."""
    return BatchPrediction(predictions=_predict(req.items))
