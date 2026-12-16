# cython: language_level=3
# distutils: language = c++
import numpy as np
from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map


cdef extern from "parallel_bktree_backends/onlinerlbwt_string_compressors_backend.cpp":
    cppclass ParallelOnlineRLBWTBKTree:
        ParallelOnlineRLBWTBKTree(string distance, int k, int threads)
        void fit(const vector[string]&, const vector[int]&)
        vector[int] predict(const string& query)
        unordered_map[int, int] predict_multiple(const string& query, const vector[int]& k_values)


cdef class CythonOnlineRLBWTParallelBKTree:
    cdef ParallelOnlineRLBWTBKTree* cobj

    def __init__(self, distance, k=3, threads=1):
        self.cobj = new ParallelOnlineRLBWTBKTree(distance, k, threads)
        if self.cobj == NULL:
            raise MemoryError('Not enough memory.')

    def __del__(self):
        del self.cobj

    def fit(self, vector[string] training, vector[int] labels):
        self.cobj.fit(training, labels)

    def predict_neighbors(self, string query):
        return self.cobj.predict(query)

    def predict(self, string query):
        neighbors = self.predict_neighbors(query)
        mode = max(set(neighbors), key=neighbors.count)
        return mode
    
    def predict_multiple_k(self, string query, vector[int] k_values):
        return self.cobj.predict_multiple(query, k_values)


def get_class_by_distance(distance: str, k: int, threads: int) -> CythonOnlineRLBWTParallelBKTree:
    if distance in ["ncd", "cdm", "clm"]:
        return CythonOnlineRLBWTParallelBKTree(distance.encode("utf-8") , k, threads)
    else:
        raise ValueError

