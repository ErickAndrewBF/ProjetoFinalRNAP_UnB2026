# cython: language_level=3
# distutils: language = c++
import numpy as np
from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
cimport cython

cdef extern from "levenshtein.hpp" namespace "seq":
    cdef cppclass LevenshteinClassifier:
        LevenshteinClassifier(int k)
        void fit(const vector[string] &ts, const vector[int] &ls)
        vector[int] predict(const string &q)
        unordered_map[int, int] predict_multiple(const string& q, const vector[int]& k_values)

cdef class CythonLevenshtein:
    cdef LevenshteinClassifier* cobj

    def __init__(self, int k=1, int num_threads=1):
        self.cobj = new LevenshteinClassifier(k)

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


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef object get_class(int k, int num_threads=1):
    return CythonLevenshtein(k, num_threads)
