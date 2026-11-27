"""Versionado ligero de datos.

Cada versión del dataset se registra en data/data_versions.json con su
ruta, hash SHA-256, número de filas y descripción. Antes de entrenar se
verifica que el archivo no haya cambiado (mismo hash) -> reproducibilidad.

Uso:
    python -m src.data_version list
    python -m src.data_version verify
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data" / "data_versions.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {"versions": {}}


def save_registry(reg: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def register(version: str, path: Path, description: str) -> dict:
    """Registra (o actualiza) una versión del dataset."""
    reg = load_registry()
    with open(path, encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1  # sin cabecera
    entry = {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path),
        "rows": rows,
        "description": description,
        "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    old = reg["versions"].get(version)
    if old and old["sha256"] == entry["sha256"]:
        entry["registered_at"] = old["registered_at"]  # sin cambios: no tocar fecha
    reg["versions"][version] = entry
    reg["latest"] = version
    save_registry(reg)
    return entry


def resolve(version: str) -> tuple[Path, dict]:
    """Devuelve la ruta de una versión y verifica que su hash coincida."""
    reg = load_registry()
    if version == "latest":
        version = reg["latest"]
    if version not in reg["versions"]:
        raise KeyError(f"Versión de datos desconocida: {version}. Disponibles: {list(reg['versions'])}")
    entry = reg["versions"][version]
    path = ROOT / entry["path"]
    actual = sha256(path)
    if actual != entry["sha256"]:
        raise ValueError(
            f"El archivo {entry['path']} cambió (hash {actual[:12]} != {entry['sha256'][:12]}). "
            "Registra una nueva versión en lugar de modificar una existente."
        )
    return path, {"version": version, **entry}


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "list"
    reg = load_registry()
    if cmd == "list":
        for v, e in reg["versions"].items():
            mark = "*" if v == reg.get("latest") else " "
            print(f"{mark} {v:4} {e['rows']:5} filas  {e['sha256'][:12]}  {e['path']}  - {e['description']}")
        return 0
    if cmd == "verify":
        ok = True
        for v in reg["versions"]:
            try:
                resolve(v)
                print(f"OK    {v}")
            except (ValueError, FileNotFoundError) as exc:
                ok = False
                print(f"FALLA {v}: {exc}")
        return 0 if ok else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
