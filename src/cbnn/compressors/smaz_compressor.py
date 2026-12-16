from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class SmazCompressor(BaseCompressor):
    """
    smaz compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = SmazCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_smaz_string_compressors import (
                smaz_string_compress,
                smaz_string_decompress,
            )

            class smaz_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return smaz_string_compress(string)

                def decompress(self, compressed):
                    return smaz_string_decompress(compressed)

            smaz = smaz_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("smaz") from e

        self.compressor = smaz
