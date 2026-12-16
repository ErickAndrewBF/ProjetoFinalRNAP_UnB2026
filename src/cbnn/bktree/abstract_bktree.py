from __future__ import annotations

import importlib
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

VALID_BKTREE_METRICS = ("ncd", "cdm", "clm")


class BKTreeWrapper:
    """Envoltorio unificado para las extensiones C++ de BK-Tree (serial y paralelo)."""

    def __init__(
        self,
        module_path: str,
        distance_metric: str = "ncd",
        top_k: int = 1,
        num_threads: int = 1,
        parallel: bool = False,
    ) -> None:
        metric = str(distance_metric).strip().lower()
        if metric not in VALID_BKTREE_METRICS:
            raise ValueError(
                f"Métrica inválida para BK-Tree: {distance_metric!r}. "
                f"Use {VALID_BKTREE_METRICS}."
            )
        if top_k < 1:
            raise ValueError(f"top_k debe ser >= 1, recibido {top_k}.")

        self.module_path = module_path
        self.distance_metric = metric
        self.top_k = int(top_k)
        self.num_threads = int(num_threads)
        self.parallel = bool(parallel)

        lib = importlib.import_module(module_path)
        if self.parallel:
            self._binded_object = lib.get_class_by_distance(
                self.distance_metric, self.top_k, self.num_threads
            )
        else:
            self._binded_object = lib.get_class_by_distance(
                self.distance_metric, self.top_k
            )

        self.train_text: List[bytes] = []
        self.train_labels: List[int] = []

    @staticmethod
    def _encode(sample: Union[str, bytes]) -> bytes:
        if isinstance(sample, bytes):
            return sample
        return str(sample).encode("utf-8")

    def fit(
        self,
        train_text: Sequence[Union[str, bytes]],
        train_labels: Sequence[int],
        seed: Optional[int] = 42,
    ) -> "BKTreeWrapper":
        """Construye el BK-Tree barajando de forma determinista (si ``seed`` no es None)."""
        if len(train_text) != len(train_labels):
            raise ValueError(
                f"Longitud distinta entre textos ({len(train_text)}) "
                f"y etiquetas ({len(train_labels)})."
            )

        n = len(train_text)
        if seed is not None and n > 1:
            rng = np.random.default_rng(seed)
            order = rng.permutation(n)
            self.train_text = [self._encode(train_text[i]) for i in order]
            self.train_labels = [int(train_labels[i]) for i in order]
        else:
            self.train_text = [self._encode(s) for s in train_text]
            self.train_labels = [int(lbl) for lbl in train_labels]

        self._binded_object.fit(self.train_text, self.train_labels)
        return self

    def predict_neighbors(self, sample: Union[str, bytes]) -> List[int]:
        """Devuelve la lista completa de los ``top_k`` vecinos (``sample_idx``) sin moda."""
        raw = self._binded_object.predict_neighbors(self._encode(sample))
        return [int(idx) for idx in raw]

    def predict_sample(self, sample: Union[str, bytes]) -> int:
        """Devuelve la etiqueta por mayoría (o el 1-NN cuando ``top_k=1``)."""
        return int(self._binded_object.predict(self._encode(sample)))

    def predict_sample_multiple(
        self,
        sample: Union[str, bytes],
        k_values_list: Sequence[int],
    ) -> Dict[int, int]:
        """Evalúa múltiples valores de K por mayoría en una sola consulta."""
        raw = self._binded_object.predict_multiple_k(
            self._encode(sample), [int(k) for k in k_values_list]
        )
        return {int(k): int(v) for k, v in raw.items()}