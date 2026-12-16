#ifndef STRING_COMPRESSORS_SHOCO_HPP
#define STRING_COMPRESSORS_SHOCO_HPP

#pragma once

#include <bit>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/shoco/shoco_header_only.hpp"

using namespace bit_string_operations;

namespace shoco_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using shoco with given compression level and
    return* the binary data. */
std::string
c_shoco_string_compress(const std::string& str)
{
  uint16_t buffer_size = (uint16_t)str.size();
  char compressed_buffer[buffer_size];
  char* uncompressed = const_cast<char*>(str.c_str());
  uint16_t compressed_length =
    (uint16_t)shoco_compress(uncompressed,
                            strlen(uncompressed),
                            compressed_buffer,
                            sizeof(compressed_buffer));
  std::ostringstream oss;
  write_uint16_to_ostringstream(buffer_size, oss);
  write_uint16_to_ostringstream(compressed_length, oss);
  write_cstring_to_ostringstream(compressed_buffer, compressed_length, oss);
  std::string compressed_out_buffer = oss.str();
  return compressed_out_buffer;
}

/* Decompress an STL string using shoco and return the original data. */
std::string
c_shoco_string_decompress(const std::string& str)
{
  std::istringstream iss(str);
  uint16_t buffer_size = read_uint16_from_istringstream(iss);
  uint16_t compressed_length = read_uint16_from_istringstream(iss);
  std::string compressed_buffer =
    read_string_from_istringstream(iss, compressed_length);
  char* compressed = const_cast<char*>(compressed_buffer.c_str());
  char decompressed_buffer[buffer_size];
  shoco_decompress(compressed,
                  compressed_length,
                  decompressed_buffer,
                  sizeof(decompressed_buffer));
  decompressed_buffer[buffer_size-1] = '\0';
  std::string outbuffer(decompressed_buffer);
  return outbuffer;
}

std::string
c_shoco_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_shoco_string_decompress(compressed1);
  std::string decompressed2 = c_shoco_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_shoco_string_compress(decompressed);
  return recompressed;
}

};

#endif