# cython: language_level=3
# distutils: language = c++

from typing import List

from libcpp.vector cimport vector
from libcpp.string cimport string


cdef extern from "brute_force_backends/shoco_string_compressors_backend.cpp":
    string c_shoco_string_compress(string& string)
    string c_shoco_string_decompress(string& string)
    string c_shoco_cat(string& string1, string& string2)

    vector[string] c_shoco_compress_list_of_strings(vector[string]&, int)
    vector[float] c_shoco_compute_distances_ncd(string&, vector[string]&, int)
    vector[float] c_shoco_compute_distances_clm(string&, vector[string]&, int)
    vector[float] c_shoco_compute_distances_cdm(string&, vector[string]&, int)


def shoco_string_compress(string: str) -> bytes:
    string_bytes = string.encode("utf-8")
    compressed = c_shoco_string_compress(string_bytes)
    return compressed


def shoco_string_decompress(string_bytes: bytes) -> str:
    decompressed = c_shoco_string_decompress(string_bytes)
    string = decompressed.decode("utf-8")
    return string


def shoco_cat(string_bytes1: bytes, string_bytes2: bytes) -> bytes:
    return c_shoco_cat(string_bytes1, string_bytes2)


def compress_list_of_strings(strings: List[str], threads: int) -> List[bytes]:
    c_strings = [s.encode('utf-8') for s in strings]
    processed = c_shoco_compress_list_of_strings(c_strings, threads)
    return processed


def compute_distances(
        test: bytes,
        train: List[bytes],
        distance: str,
        threads: int
) -> List[float]:
    if distance == "ncd":
        return c_shoco_compute_distances_ncd(test, train, threads)
    elif distance == "cdm":
        return c_shoco_compute_distances_cdm(test, train, threads)
    elif distance == "clm":
        return c_shoco_compute_distances_clm(test, train, threads)
    else:
        raise ValueError
