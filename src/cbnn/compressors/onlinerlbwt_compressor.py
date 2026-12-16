from ..compressors.base import BaseCompressor
from ..exceptions import MissingDependencyException


class OnlineRLBWTCompressor(BaseCompressor):
    """
    onlinerlbwt compressor that inherits from
    `legacy_npc_gzip.compressors.base.BaseCompressor`

    >>> compressor: BaseCompressor = OnlineRLBWTCompressor()
    >>> example: str = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self) -> None:
        super().__init__(self)

        try:
            from ..extensions.brute_force.bruteforce_onlinerlbwt_string_compressors import (
                onlinerlbwt_string_compress,
                onlinerlbwt_string_decompress,
            )

            class onlinerlbwt_binder:
                def compress(self, string):
                    if type(string) == bytes:
                        string = string.decode("utf-8")
                    return onlinerlbwt_string_compress(string)

                def decompress(self, compressed):
                    return onlinerlbwt_string_decompress(compressed)

            onlinerlbwt = onlinerlbwt_binder()
        except ModuleNotFoundError as e:
            raise MissingDependencyException("onlinerlbwt") from e

        self.compressor = onlinerlbwt
