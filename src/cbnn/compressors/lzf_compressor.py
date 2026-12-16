from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class LzfCompressor(BaseCompressor):
    """
    lzf compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = LzfCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_lzf_string_compressors import (
                lzf_string_compress,
                lzf_string_decompress,
            )

            class lzf_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return lzf_string_compress(string)

                def decompress(self, compressed):
                    return lzf_string_decompress(compressed)

            lzf = lzf_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("lzf") from e

        self.compressor = lzf
