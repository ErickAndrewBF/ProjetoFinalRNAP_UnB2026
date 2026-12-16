from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class LzavCompressor(BaseCompressor):
    """
    lzav compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = LzavCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_lzav_string_compressors import (
                lzav_string_compress,
                lzav_string_decompress,
            )

            class lzav_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return lzav_string_compress(string)

                def decompress(self, compressed):
                    return lzav_string_decompress(compressed)

            lzav = lzav_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("lzav") from e

        self.compressor = lzav
