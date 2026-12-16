from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class QuicklzCompressor(BaseCompressor):
    """
    quicklz compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = QuicklzCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_quicklz_string_compressors import (
                quicklz_string_compress,
                quicklz_string_decompress,
            )

            class quicklz_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return quicklz_string_compress(string)

                def decompress(self, compressed):
                    return quicklz_string_decompress(compressed)

            quicklz = quicklz_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("quicklz") from e

        self.compressor = quicklz
