from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class LzmaCompressor(BaseCompressor):
    """
    lzma compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = LzmaCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_lzma_string_compressors import (
                lzma_string_compress,
                lzma_string_decompress,
            )

            class lzma_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return lzma_string_compress(string)

                def decompress(self, compressed):
                    return lzma_string_decompress(compressed)

            lzma = lzma_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("lzma") from e

        self.compressor = lzma
