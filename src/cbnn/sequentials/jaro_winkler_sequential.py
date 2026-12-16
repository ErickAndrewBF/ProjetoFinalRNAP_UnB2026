from src.cbnn.sequentials.abstract_sequential import AbstractSequential

class JaroWinklerSequential(AbstractSequential):
    def get_library(self):
        import src.cbnn.extensions.seq_algorithms.seq_jarowinkler as lib
        return lib