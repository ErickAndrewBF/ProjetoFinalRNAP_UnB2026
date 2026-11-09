from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple

class AbstractSequential(ABC):
    def __init__(self, top_k: int = 1, num_threads: int = -1):
        self._top_k = top_k
        self._num_threads = num_threads
        self._binded_object = self.get_binded_object(top_k, num_threads)

    @abstractmethod
    def get_library(self):
        pass

    def get_binded_object(self, top_k, num_threads):
        lib = self.get_library()
        return lib.get_class(top_k, num_threads)

    def fit(self, train_text: list, train_labels: list):
        # Convertimos a bytes para C++
        self.train_text = [s.encode("utf-8") for s in train_text]
        self.train_labels = train_labels
        self._binded_object.fit(self.train_text, self.train_labels)

    def predict_sample(self, sample: str) -> int:
        s = sample.encode("utf-8")
        predicted_label = self._binded_object.predict(s)
        return predicted_label