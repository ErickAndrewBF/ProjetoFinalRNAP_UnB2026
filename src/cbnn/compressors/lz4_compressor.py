from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class Lz4Compressor(BaseCompressor):
    """
    lz4 compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = Lz4Compressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_lz4_string_compressors import (
                lz4_string_compress,
                lz4_string_decompress,
            )

            class lz4_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return lz4_string_compress(string)

                def decompress(self, compressed):
                    return lz4_string_decompress(compressed)

            lz4 = lz4_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("lz4") from e

        self.compressor = lz4
