"""Utilidades compartidas por la suite de ``tests/`` (Fase 14).

``scripts/`` no es un paquete (los scripts se ejecutan sueltos), así que las
pruebas los cargan con :func:`load_script` e ``importlib``. La raíz del
repositorio se añade a ``sys.path`` para que ``import src`` funcione tanto con
``python -m unittest discover -s tests`` como con ``python -m unittest
tests.test_fase13_evaluation``.
"""

from __future__ import annotations

import doctest
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType

#: Raíz del repositorio (``tests/`` -> ``..``).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: Directorio de las pruebas.
TESTS_DIR: Path = Path(__file__).resolve().parent


def load_script(name: str) -> ModuleType:
    """Importa ``scripts/<name>.py`` como módulo.

    Parameters
    ----------
    name:
        Nombre del script sin extensión (``run_reranking``,
        ``evaluate_experiments``, ``plot_comparison``).

    Returns
    -------
    types.ModuleType
        Módulo ejecutado (queda registrado en ``sys.modules``).

    Examples
    --------
    >>> module = load_script("plot_comparison")
    >>> module.VALID_MODES[0]
    'bar'
    """
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    if not path.is_file():  # pragma: no cover - error de configuración
        raise FileNotFoundError(f"No existe el script {path}.")
    module_name = f"tests_scripts_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"No se pudo cargar {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def script_doctests(name: str) -> unittest.TestSuite:
    """``TestSuite`` con los *doctests* de ``scripts/<name>.py``.

    Examples
    --------
    >>> suite = script_doctests("plot_comparison")
    >>> suite.countTestCases() > 0
    True
    """
    return doctest.DocTestSuite(load_script(name))


def has_faiss() -> bool:
    """``True`` si ``faiss`` está instalado en el entorno (dependencia opcional).

    Examples
    --------
    >>> isinstance(has_faiss(), bool)
    True
    """
    try:
        import faiss  # noqa: F401,PLC0415 - comprobación de disponibilidad
    except ImportError:
        return False
    return True


__all__ = [
    "PROJECT_ROOT",
    "TESTS_DIR",
    "has_faiss",
    "load_script",
    "script_doctests",
]
