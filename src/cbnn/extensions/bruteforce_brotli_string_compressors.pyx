# cython: language_level=3
# distutils: language = c++

from typing import List

from libcpp.vector cimport vector
from libcpp.string cimport string


cdef extern from "brute_force_backends/brotli_string_compressors_backend.cpp":
    string c_brotli_string_compress(string& string)
    string c_brotli_string_decompress(string& string)
    string c_brotli_cat(string& string1, string& string2)

    vector[string] c_brotli_compress_list_of_strings(vector[string]&, int)
    vector[float] c_brotli_compute_distances_ncd(string&, vector[string]&, int)
    vector[float] c_brotli_compute_distances_clm(string&, vector[string]&, int)
    vector[float] c_brotli_compute_distances_cdm(string&, vector[string]&, int)


def brotli_string_compress(string: str) -> bytes:
    string_bytes = string.encode("utf-8")
    compressed = c_brotli_string_compress(string_bytes)
    return compressed


def brotli_string_decompress(string_bytes: bytes) -> str:
    decompressed = c_brotli_string_decompress(string_bytes)
    string = decompressed.decode("utf-8")
    return string


def brotli_cat(string_bytes1: bytes, string_bytes2: bytes) -> bytes:
    return c_brotli_cat(string_bytes1, string_bytes2)


def compress_list_of_strings(strings: List[str], threads: int) -> List[bytes]:
    c_strings = [s.encode('utf-8') for s in strings]
    processed = c_brotli_compress_list_of_strings(c_strings, threads)
    return processed


def compute_distances(
        test: bytes,
        train: List[bytes],
        distance: str,
        threads: int
) -> List[float]:
    if distance == "ncd":
        return c_brotli_compute_distances_ncd(test, train, threads)
    elif distance == "cdm":
        return c_brotli_compute_distances_cdm(test, train, threads)
    elif distance == "clm":
        return c_brotli_compute_distances_clm(test, train, threads)
    else:
        raise ValueError
