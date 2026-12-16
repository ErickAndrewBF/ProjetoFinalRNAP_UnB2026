#ifndef STRING_COMPRESSORS_LZ4_HPP
#define STRING_COMPRESSORS_LZ4_HPP

#pragma once

#include <bit>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/lz4/lz4.h"
#include "third_party/lz4/lz4frame.h"

using namespace bit_string_operations;

namespace lz4_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using lz4 with given compression level and
    return* the binary data. */
std::string
c_lz4_string_compress(const std::string& uncompressed_string)
{
  const char* src = uncompressed_string.c_str();
  uint16_t src_size = uncompressed_string.length();
  int max_dst_size = LZ4_compressBound(src_size);
  char compressed_data[max_dst_size];
  uint16_t compresssed_size =
    LZ4_compress_default(src, compressed_data, src_size, max_dst_size);
  std::ostringstream oss;
  write_uint16_to_ostringstream(src_size, oss);
  write_uint16_to_ostringstream(compresssed_size, oss);
  write_cstring_to_ostringstream(compressed_data, compresssed_size, oss);
  std::string compressed_string = oss.str();
  return compressed_string;
}

/* Decompress an STL string using lz4 and return the original data. */
std::string
c_lz4_string_decompress(const std::string& str)
{
  std::istringstream iss(str);
  uint16_t src_size = read_uint16_from_istringstream(iss);
  uint16_t compressed_data_size = read_uint16_from_istringstream(iss);
  std::string compressed_string =
    read_string_from_istringstream(iss, compressed_data_size);
  const char* compressed_data = compressed_string.c_str();
  char decompressed_data[src_size];
  int decompressed_size = LZ4_decompress_safe(
    compressed_data, decompressed_data, compressed_data_size, src_size);
  std::string decompressed_string;
  decompressed_string.assign(decompressed_data, 0, decompressed_size);
  return decompressed_string;
}

std::string
c_lz4_cat(const std::string& str1, const std::string& str2)
{
  std::string decompressed1 = c_lz4_string_decompress(str1);
  std::string decompressed2 = c_lz4_string_decompress(str2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_lz4_string_compress(decompressed);
  return recompressed;
}

};

#endif