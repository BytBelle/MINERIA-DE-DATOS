"""Pruebas del consumo de APIs externas, sin internet: se simulan las respuestas con httpx.MockTransport."""
import httpx
from fastapi.testclient import TestClient

from app.main import app
from client.consume_external import HEADERS, VINOS, enrich, new_client, predict_and_enrich, wikipedia_summary


def _handler(request: httpx.Request) -> httpx.Response:
    if request.url.host == "api.gbif.org":
        return httpx.Response(200, json={"scientificName": "Vitis vinifera L.", "rank": "SPECIES", "family": "Vitaceae",
                                         "order": "Vitales", "matchType": "EXACT", "confidence": 98})
    if request.url.host == "en.wikipedia.org":
        return httpx.Response(200, json={"title": "Red wine", "description": "type of wine", "extract": "texto",
                                         "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Red_wine"}}})
    return httpx.Response(404)


def _offline(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("sin red")


def test_enrich_con_apis_externas():
    with httpx.Client(transport=httpx.MockTransport(_handler)) as ext:
        out = enrich(ext, "red")
    assert out["gbif"]["family"] == "Vitaceae"
    assert out["wikipedia"]["url"].endswith("Red_wine")


def test_enrich_no_se_rompe_sin_red():
    with httpx.Client(transport=httpx.MockTransport(_offline)) as ext:
        out = enrich(ext, "red")
    assert "error" in out["gbif"] and "error" in out["wikipedia"]


def test_nuestra_api_mas_apis_externas():
    with TestClient(app) as api, httpx.Client(transport=httpx.MockTransport(_handler)) as ext:
        res = predict_and_enrich(api, ext, VINOS[0])
    assert res["prediction"]["quality_class"] in {"baja", "media", "alta"}
    assert res["external"]["gbif"]["scientific_name"].startswith("Vitis vinifera")
    assert res["external"]["wine_type"] == VINOS[0]["wine_type"]


def test_cliente_externo_se_crea_con_user_agent_valido():
    with new_client() as c:
        assert "WineFastAPIDemo" in c.headers["user-agent"]


def test_wikipedia_usa_via_alternativa_si_rest_da_403():
    def handler(request: httpx.Request) -> httpx.Response:
        if "rest_v1" in request.url.path:
            return httpx.Response(403)
        if request.url.path == "/w/api.php":
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "White wine", "extract": "texto"}}}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as ext:
        out = wikipedia_summary(ext, "white")
    assert out["extract"] == "texto" and out["url"].endswith("White_wine")


def test_user_agent_incluye_contacto():
    assert "contacto:" in HEADERS["User-Agent"] and "@" in HEADERS["User-Agent"]
