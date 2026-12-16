from src.cbnn.sequentials.abstract_sequential import AbstractSequential

class SimonWhiteSequential(AbstractSequential):
    def get_library(self):
        import src.cbnn.cpp_core.seq_algorithms.seq_simonwhite as lib
        return lib