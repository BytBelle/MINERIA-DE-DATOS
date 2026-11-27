"""Consumo de APIs EXTERNAS (públicas, gratuitas y sin clave) para enriquecer la predicción.

Flujo (fase de despliegue de CRISP-DM):
    1. Se consulta NUESTRA API  -> POST /predict        (calidad predicha del vino)
    2. Se consulta la API GBIF  -> /v1/species/match    (taxonomía de la uva: Vitis vinifera)
    3. Se consulta Wikipedia    -> /api/rest_v1/page/summary (artículo del tipo de vino: tinto o blanco)

Uso (necesita internet; la API local debe estar levantada salvo que se use --wine-type):
    python -m client.consume_external
    python -m client.consume_external --wine-type red       # solo APIs externas
"""
from __future__ import annotations

import argparse
import os
import sys

import httpx

from app.examples import EXAMPLES

GBIF_URL = "https://api.gbif.org/v1/species/match"
WIKI_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKI_ACTION_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia exige identificarse con un contacto (política de User-Agent); sin él responde 403.
# Cambia el correo con la variable de entorno API_CONTACT_EMAIL.
CONTACT = os.environ.get("API_CONTACT_EMAIL", "estudiante.mineria@example.org")
HEADERS = {
    "User-Agent": f"WineFastAPIDemo/1.0 (curso Mineria de Datos; contacto: {CONTACT}) httpx",
    "Accept": "application/json",
}

GRAPE = "Vitis vinifera"  # la especie de uva de la que proviene el vino
WINE_TYPES = {"red": "Red wine", "white": "White wine"}  # tipo de vino -> título del artículo en Wikipedia

VINOS = [e["features"] for e in EXAMPLES if e["name"] in ("Tinto · calidad baja", "Blanco · calidad media", "Blanco · calidad alta")]


def new_client() -> httpx.Client:
    return httpx.Client(timeout=10, headers=HEADERS, follow_redirects=True)


def wiki_title(wine_type: str) -> str:
    return WINE_TYPES[wine_type]


def gbif_match(client: httpx.Client, wine_type: str) -> dict:
    """Taxonomía de la uva (Vitis vinifera). No depende del tipo de vino: tinto y blanco salen de la misma especie."""
    r = client.get(GBIF_URL, params={"name": GRAPE})
    r.raise_for_status()
    d = r.json()
    return {
        "scientific_name": d.get("scientificName"),
        "rank": d.get("rank"),
        "family": d.get("family"),
        "order": d.get("order"),
        "match": d.get("matchType"),
        "confidence": d.get("confidence"),
    }


def _wikipedia_action_api(client: httpx.Client, wine_type: str) -> dict:
    """Vía alternativa (MediaWiki Action API) si el endpoint REST responde con error."""
    title = wiki_title(wine_type)
    r = client.get(WIKI_ACTION_URL, params={"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                            "redirects": 1, "titles": title, "format": "json"})
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    return {
        "title": page.get("title", title),
        "description": None,
        "extract": page.get("extract"),
        "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
    }


def wikipedia_summary(client: httpx.Client, wine_type: str) -> dict:
    try:
        r = client.get(WIKI_URL + wiki_title(wine_type).replace(" ", "_"))
        r.raise_for_status()
    except httpx.HTTPStatusError:
        return _wikipedia_action_api(client, wine_type)
    d = r.json()
    return {
        "title": d.get("title"),
        "description": d.get("description"),
        "extract": d.get("extract"),
        "url": d.get("content_urls", {}).get("desktop", {}).get("page"),
    }


def enrich(client: httpx.Client, wine_type: str) -> dict:
    """Consulta las APIs externas; si una falla (sin red, 404...) devuelve el error sin romper."""
    out: dict = {"wine_type": wine_type}
    for key, fn in (("gbif", gbif_match), ("wikipedia", wikipedia_summary)):
        try:
            out[key] = fn(client, wine_type)
        except (httpx.HTTPError, ValueError) as exc:
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def predict_and_enrich(api: httpx.Client, ext: httpx.Client, wine: dict) -> dict:
    r = api.post("/predict", json=wine)
    r.raise_for_status()
    pred = r.json()
    return {"input": wine, "prediction": pred, "external": enrich(ext, wine["wine_type"])}


def show(external: dict) -> None:
    g, w = external["gbif"], external["wikipedia"]
    print("   GBIF (uva):", g if "error" in g else f"{g['scientific_name']} | familia {g['family']} | orden {g['order']} | match {g['match']}")
    if "error" in w:
        print("   Wikipedia :", w)
    else:
        print(f"   Wikipedia : {w['title']}" + (f" - {w['description']}" if w.get("description") else ""))
        print(f"               {(w['extract'] or '')[:200]}...")
        print(f"               {w['url']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--wine-type", choices=list(WINE_TYPES), help="saltar la API local y consultar solo las externas")
    args = ap.parse_args()

    with new_client() as ext:
        if args.wine_type:
            print(f"Tipo de vino: {args.wine_type}")
            show(enrich(ext, args.wine_type))
            return 0
        try:
            with httpx.Client(base_url=args.base_url, timeout=10) as api:
                for i, vino in enumerate(VINOS, 1):
                    res = predict_and_enrich(api, ext, vino)
                    p = res["prediction"]
                    print(f"{i}) {vino['wine_type']} alcohol={vino['alcohol']}%\n   Nuestra API: calidad {p['quality_class']} {p['probabilities']}")
                    show(res["external"])
        except httpx.ConnectError:
            print("No se pudo conectar a la API local. Levántala primero: uvicorn app.main:app", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
