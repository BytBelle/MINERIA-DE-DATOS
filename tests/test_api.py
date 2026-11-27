from fastapi.testclient import TestClient

from app.examples import EXAMPLES
from app.main import app

BY_NAME = {e["name"]: e["features"] for e in EXAMPLES}
BLANCO_ALTA = BY_NAME["Blanco · calidad alta"]
BLANCO_BAJA = BY_NAME["Blanco · calidad baja"]


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict():
    with TestClient(app) as c:
        r = c.post("/predict", json=BLANCO_ALTA)
        assert r.status_code == 200
        body = r.json()
        assert body["quality_class"] == "alta"
        assert list(body["probabilities"]) == ["baja", "media", "alta"]  # orden natural
        assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_ejemplos_reales_se_clasifican_como_su_clase():
    with TestClient(app) as c:
        for e in EXAMPLES:
            assert c.post("/predict", json=e["features"]).json()["quality_class"] == e["real"], e["name"]
        assert len(c.get("/examples").json()) == len(EXAMPLES)


def test_predict_batch():
    with TestClient(app) as c:
        r = c.post("/predict/batch", json={"items": [BLANCO_ALTA, BLANCO_BAJA]})
        assert [p["quality_class"] for p in r.json()["predictions"]] == ["alta", "baja"]


def test_validation_error():
    with TestClient(app) as c:
        assert c.post("/predict", json={**BLANCO_ALTA, "alcohol": -1}).status_code == 422
        assert c.post("/predict", json={**BLANCO_ALTA, "wine_type": "rosado"}).status_code == 422
        faltante = {k: v for k, v in BLANCO_ALTA.items() if k != "ph"}
        assert c.post("/predict", json=faltante).status_code == 422


def test_model_info_has_data_version():
    with TestClient(app) as c:
        meta = c.get("/model/info").json()
        assert meta["data"]["version"] == "v3"
        assert len(meta["data"]["sha256"]) == 64
        assert meta["classes"] == ["baja", "media", "alta"]
        assert meta["metrics"]["accuracy"] > meta["metrics"]["baseline_accuracy"]  # mejor que la clase mayoritaria


def test_docs_available():
    with TestClient(app) as c:
        assert c.get("/docs").status_code == 200
        assert c.get("/scalar").status_code == 200
        assert c.get("/openapi.json").status_code == 200
