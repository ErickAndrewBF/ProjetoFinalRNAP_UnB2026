from src.cbnn.compressors.base import BaseCompressor
from src.cbnn.exceptions import MissingDependencyException

class ZlibCompressor(BaseCompressor):
    """
    zlib compressor that inherits from
    `src.cbnn.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = ZlibCompressor()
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
            from ..extensions.brute_force.bruteforce_zlib_string_compressors import (
                zlib_string_compress,
                zlib_string_decompress,
            )

            class zlib_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return zlib_string_compress(string)

                def decompress(self, compressed):
                    return zlib_string_decompress(compressed)

            zlib = zlib_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("zlib") from e

        self.compressor = zlib