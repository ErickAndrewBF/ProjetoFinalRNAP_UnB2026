# cython: language_level=3
# distutils: language = c++
from libcpp.vector cimport vector
from libcpp.string cimport string
cimport cython

cdef extern from "jarowinkler.hpp" namespace "seq":
    cdef cppclass JaroWinklerClassifier:
        JaroWinklerClassifier(int k)
        void fit(const vector[string]& ts, const vector[int]& ls)
        vector[int] predict(const string& q)

cdef class CythonJaroWinkler:
    cdef JaroWinklerClassifier* cobj
    def __init__(self, int k, int num_threads=1):
        self.cobj = new JaroWinklerClassifier(k)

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

@cython.boundscheck(False)
@cython.wraparound(False)
cpdef object get_class(int k, int num_threads=1):
    return CythonJaroWinkler(k, num_threads)
