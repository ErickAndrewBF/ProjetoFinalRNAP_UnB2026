from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class FSECompressor(BaseCompressor):
    """
    fse compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = FSECompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_fse_string_compressors import (
                fse_string_compress,
                fse_string_decompress,
            )

            class fse_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return fse_string_compress(string)

                def decompress(self, compressed):
                    return fse_string_decompress(compressed)

            fse = fse_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("fse") from e

        self.compressor = fse
