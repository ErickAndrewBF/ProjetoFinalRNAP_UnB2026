# cython: language_level=3
# distutils: language = c++
from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
cimport cython

cdef extern from "damerau.hpp" namespace "seq":
    cdef cppclass DamerauLevenshteinClassifier:
        DamerauLevenshteinClassifier(int k)
        void fit(const vector[string]& ts, const vector[int]& ls)
        vector[int] predict(const string& q)
        unordered_map[int, int] predict_multiple(const string& q, const vector[int]& k_values)

cdef class CythonDamerau:
    cdef DamerauLevenshteinClassifier* cobj
    def __init__(self, int k, int num_threads=1):
        self.cobj = new DamerauLevenshteinClassifier(k)

    def __dealloc__(self):
        del self.cobj

    def fit(self, vector[string] ts, vector[int] ls):
        self.cobj.fit(ts, ls)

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
    return CythonDamerau(k, num_threads)
