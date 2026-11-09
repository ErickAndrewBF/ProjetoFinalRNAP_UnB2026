import numpy as np
from typing import List, Tuple

from .base_cbnn import BaseCBNN
from src.cbnn.compressors.base import BaseCompressor
from src.cbnn.metrics import Distance, concatenate_with_space

class BruteForceCBNN(BaseCBNN):
    def __init__(self, compressor: BaseCompressor, distance_metric: str = "ncd"):
        """
        Re-ranker lineal puro usando tus compresores heredados.
        """
        self.compressor = compressor
        self.distance_metric = distance_metric
        
        # Estado interno para los K1 candidatos
        self.candidate_texts = []
        self.candidate_compressed_lengths = []

    def build_structure(self, candidate_texts: List[str]) -> None:
        """
        Para fuerza bruta, la 'estructura' es simplemente pre-comprimir 
        los K1 candidatos individualmente.
        """
        self.candidate_texts = candidate_texts
        
        # Pre-calcula C(y) para los K1 candidatos devueltos por la fase ANN
        self.candidate_compressed_lengths = np.array([
            self.compressor.get_compressed_length(text) for text in candidate_texts
        ])

    def re_rank(self, query_text: str, k2: int) -> Tuple[List[int], List[float]]:
        """
        Aplica NCD (u otra métrica) iterando solo sobre los K1 candidatos.
        """
        # C(x)
        query_compressed = self.compressor.get_compressed_length(query_text)
        query_array = np.full(len(self.candidate_texts), query_compressed)
        
        # C(xy)
        combined_lengths = []
        for text in self.candidate_texts:
            # Usando tu agregador exacto heredado
            combined_text = concatenate_with_space(query_text, text)
            combined_lengths.append(self.compressor.get_compressed_length(combined_text))
            
        combined_array = np.array(combined_lengths)
        
        # Usando tu clase Distance vectorizada
        dist_calculator = Distance(
            compressed_values_a=self.candidate_compressed_lengths,
            compressed_values_b=query_array,
            compressed_values_ab=combined_array
        )
        
        # Extraer la métrica deseada dinámicamente
        distances = getattr(dist_calculator, self.distance_metric)

        # Obtener los top K2 índices con menor distancia informacional
        top_indices = np.argsort(distances)[:k2].tolist()
        top_distances = distances[top_indices].tolist()
        
        return top_indices, top_distances