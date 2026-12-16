from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class ShocoCompressor(BaseCompressor):
    """
    shoco compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = ShocoCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_shoco_string_compressors import (
                shoco_string_compress,
                shoco_string_decompress,
            )

            class shoco_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return shoco_string_compress(string)

                def decompress(self, compressed):
                    return shoco_string_decompress(compressed)

            shoco = shoco_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("shoco") from e

        self.compressor = shoco
