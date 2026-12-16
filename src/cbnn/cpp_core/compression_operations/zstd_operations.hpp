#ifndef STRING_COMPRESSORS_ZSTD_HPP
#define STRING_COMPRESSORS_ZSTD_HPP

#pragma once

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/zstd/zstd.h"
#include <bit>

using namespace bit_string_operations;

namespace zstd_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using zstd with given compression level and
    return* the binary data. */
std::string
c_zstd_string_compress(const std::string& uncompressed_string)
{
  uint16_t src_size = uncompressed_string.size();
  int max_dst_size = ZSTD_compressBound(src_size);
  std::string compressed_string(max_dst_size, 0);
  uint16_t compressed_size = ZSTD_compress(compressed_string.data(),
                                           max_dst_size,
                                           uncompressed_string.data(),
                                           src_size,
                                           ZSTD_greedy);
  if (ZSTD_isError(compressed_size)) {
    throw std::runtime_error(
      "ZSTD_isError: received negative value at compression");
  }
  compressed_string.resize(compressed_size);
  std::ostringstream oss;
  write_uint16_to_ostringstream(src_size, oss);
  write_uint16_to_ostringstream(compressed_size, oss);
  write_cstring_to_ostringstream(
    compressed_string.c_str(), compressed_size, oss);
  std::string compressed_data = oss.str();
  return compressed_data;
}

/* Decompress an STL string using zstd and return the original data. */
std::string
c_zstd_string_decompress(const std::string& str)
{
  std::istringstream iss(str);
  uint16_t src_size = read_uint16_from_istringstream(iss);
  uint16_t compressed_data_size = read_uint16_from_istringstream(iss);
  std::string compressed_string =
    read_string_from_istringstream(iss, compressed_data_size);
  std::string decompressed_string(src_size, 0);
  size_t decompressed_size = ZSTD_decompress(decompressed_string.data(),
                                             src_size,
                                             compressed_string.data(),
                                             compressed_data_size);
  if (ZSTD_isError(decompressed_size)) {
    throw std::runtime_error(
      "ZSTD_isError: received negative value at decompression");
  }

  decompressed_string.resize(decompressed_size);
  return decompressed_string;
}

std::string
c_zstd_cat(const std::string& str1, const std::string& str2)
{
  std::string decompressed1 = c_zstd_string_decompress(str1);
  std::string decompressed2 = c_zstd_string_decompress(str2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_zstd_string_compress(decompressed);
  return recompressed;
}

};

#endif