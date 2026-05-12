"""Carga de configuración desde params.yaml."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_FILE = PROJECT_ROOT / "params.yaml"


def load_params(path: Path = PARAMS_FILE) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    """Resuelve rutas relativas al root del proyecto."""
    return PROJECT_ROOT / relative_path
