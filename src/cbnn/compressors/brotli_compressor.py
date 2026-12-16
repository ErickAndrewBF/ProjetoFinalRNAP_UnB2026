from src.cbnn.compressors.base import BaseCompressor
from src.cbnn.exceptions import MissingDependencyException

class BrotliCompressor(BaseCompressor):
    """
    brotli compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = BrotliCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_brotli_string_compressors import (
                brotli_string_compress,
                brotli_string_decompress,
            )

            class brotli_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return brotli_string_compress(string)

                def decompress(self, compressed):
                    return brotli_string_decompress(compressed)

            brotli = brotli_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("brotli") from e

        self.compressor = brotli
