from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class FsstCompressor(BaseCompressor):
    """
    fsst compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = FsstCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_fsst_string_compressors import (
                fsst_string_compress,
                fsst_string_decompress,
            )

            class fsst_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return fsst_string_compress(string)

                def decompress(self, compressed):
                    return fsst_string_decompress(compressed)

            fsst = fsst_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("fsst") from e

        self.compressor = fsst
