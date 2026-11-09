from src.cbnn.sequentials.abstract_sequential import AbstractSequential

class LevenshteinSequential(AbstractSequential):
    def get_library(self):
        import src.cbnn.cpp_core.seq_algorithms.seq_levenshtein as lib
        return lib