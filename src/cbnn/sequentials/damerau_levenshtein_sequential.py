from src.cbnn.sequentials.abstract_sequential import AbstractSequential

class DamerauLevenshteinSequential(AbstractSequential):
    def get_library(self):
        import src.cbnn.extensions.seq_algorithms.seq_damerau as lib
        return lib