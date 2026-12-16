from src.cbnn.compressors.base import BaseCompressor
from src.cbnn.exceptions import MissingDependencyException

class ZstdCompressor(BaseCompressor):
    """
    zstd compressor that inherits from
    `src.cbnn.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = ZstdCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            # Importamos desde tu extensión Cython compilada
            from ..extensions.brute_force.bruteforce_zstd_string_compressors import (
                zstd_string_compress,
                zstd_string_decompress,
            )

            class zstd_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return zstd_string_compress(string)

                def decompress(self, compressed):
                    return zstd_string_decompress(compressed)

            zstd = zstd_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("zstd") from e

        self.compressor = zstd