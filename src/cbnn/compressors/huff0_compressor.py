from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class Huff0Compressor(BaseCompressor):
    """
    huff0 compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = Huff0Compressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_huff0_string_compressors import (
                huff0_string_compress,
                huff0_string_decompress,
            )

            class huff0_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return huff0_string_compress(string)

                def decompress(self, compressed):
                    return huff0_string_decompress(compressed)

            huff0 = huff0_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("huff0") from e

        self.compressor = huff0
