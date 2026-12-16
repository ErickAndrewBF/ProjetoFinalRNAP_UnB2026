from abc import ABC, abstractmethod
from typing import List, Tuple

class BaseCBNN(ABC):
    @abstractmethod
    def build_structure(self, candidate_texts: List[str], candidate_labels: List[int]) -> None:
        """
        Prepara la estructura de los K1 candidatos para la métrica informacional.
        En Fuerza Bruta: Solo almacena listas.
        En BK-Tree: Construye el sub-árbol en memoria para este subconjunto.
        """
        pass

    @abstractmethod
    def re_rank(self, query_text: str, k2: int) -> Tuple[List[int], List[float]]:
        """
        Aplica métricas basadas en compresión (NCD, CDM) contra la estructura construida.
        Retorna:
            - top_labels (List[int]): Etiquetas de los k2 textos más similares informacionalmente.
            - ncd_distances (List[float]): Valores crudos de la distancia de compresión.
        """
        pass