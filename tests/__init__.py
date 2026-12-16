"""Suite oficial de pruebas del proyecto (Fase 14).

Ejecución::

    env/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
from pathlib import Path

#: Raíz del repositorio (``tests/`` -> ``..``).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

__all__ = ["PROJECT_ROOT"]
