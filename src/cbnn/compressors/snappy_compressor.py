from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class SnappyCompressor(BaseCompressor):
    """
    brotli compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = SnappyCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            # import snappy
            from ..extensions.brute_force.bruteforce_snappy_string_compressors import (
                snappy_string_compress,
                snappy_string_decompress,
            )

            class snappy_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return snappy_string_compress(string)

                def decompress(self, compressed):
                    return snappy_string_decompress(compressed)

            snappy = snappy_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("snappy") from e

        self.compressor = snappy
