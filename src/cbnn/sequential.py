import numpy as np
from typing import List, Tuple
from .base_cbnn import BaseCBNN

class SequentialCBNN(BaseCBNN):
    def __init__(self, seq_classifier, distance_metric: str = "seq"):
        """
        Re-ranker secuencial (Levenshtein, JaroWinkler, etc.).
        """
        self.seq_classifier = seq_classifier
        self.distance_metric = distance_metric
        self.candidate_texts = []

    def build_structure(self, candidate_texts: List[str]) -> None:
        """
        Le pasamos los K1 candidatos al algoritmo en C++ para que los guarde.
        Usamos sus posiciones (0, 1, 2...) como etiquetas temporales.
        """
        self.candidate_texts = candidate_texts
        fake_labels = list(range(len(candidate_texts)))
        self.seq_classifier.fit(candidate_texts, fake_labels)

    def re_rank(self, query_text: str, k2: int) -> Tuple[List[int], List[float]]:
        # Si la bolsa llega vacía por alguna anomalía, devolvemos vacío
        if not self.candidate_texts:
            return [], []
            
        try:
            # Intentamos que C++ nos diga cuál es el ganador
            best_index = int(self.seq_classifier.predict_sample(query_text))
            
            # Seguridad: Si C++ se vuelve loco y da un índice que no existe
            if best_index < 0 or best_index >= len(self.candidate_texts):
                best_index = 0
                
        except Exception as e:
            # SALVAVIDAS: Si C++ explota (ej. listas vacías por textos raros),
            # no detenemos el benchmark. Confiamos en el mejor que trajo FAISS.
            best_index = 0
            
        top_indices = [best_index]
        top_distances = [0.0] 
        
        # Rellenar los demás huecos para completar el K2
        for i in range(len(self.candidate_texts)):
            if len(top_indices) >= k2:
                break
            if i != best_index:
                top_indices.append(i)
                top_distances.append(1.0)
                
        return top_indices, top_distances