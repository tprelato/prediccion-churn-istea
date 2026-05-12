"""Entry point: entrena los modelos y serializa el mejor.

Uso desde la raíz del proyecto:
    python -m scripts.train
o:
    python scripts/train.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import run_training


if __name__ == "__main__":
    run_training()
