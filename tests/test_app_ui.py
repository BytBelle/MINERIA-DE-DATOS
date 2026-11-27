from fastapi.testclient import TestClient

import app.main as main


def test_web_app_se_sirve():
    with TestClient(main.app) as c:
        r = c.get("/app")
        assert r.status_code == 200 and "Wine Quality" in r.text


def test_wine_type_usa_apis_externas(monkeypatch):
    monkeypatch.setattr(main, "_external", lambda t: {"wine_type": t, "gbif": {"family": "Vitaceae"}, "wikipedia": {}})
    with TestClient(main.app) as c:
        assert c.get("/wine-type/red").json()["gbif"]["family"] == "Vitaceae"


def test_wine_type_desconocido_da_404():
    with TestClient(main.app) as c:
        assert c.get("/wine-type/rosado").status_code == 404
