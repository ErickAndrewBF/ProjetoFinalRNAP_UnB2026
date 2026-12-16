from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class GzipCompressor(BaseCompressor):
    """
    gzip compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = GzipCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_gzip_string_compressors import (
                gzip_string_compress,
                gzip_string_decompress,
            )

            class gzip_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return gzip_string_compress(string)

                def decompress(self, compressed):
                    return gzip_string_decompress(compressed)

            gzip = gzip_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("gzip") from e

        self.compressor = gzip
