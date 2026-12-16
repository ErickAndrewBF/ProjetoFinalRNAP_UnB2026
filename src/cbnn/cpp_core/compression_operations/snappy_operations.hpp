#ifndef STRING_COMPRESSORS_SNAPPY_HPP
#define STRING_COMPRESSORS_SNAPPY_HPP

#pragma once

#include <bit>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/snappy/snappy-internal.h"
#include "third_party/snappy/snappy-sinksource.h"
#include "third_party/snappy/snappy.h"

using namespace bit_string_operations;

namespace snappy_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using snappy with given compression level and
    return* the binary data. */
std::string
c_snappy_string_compress(const std::string& uncompressed)
{
  std::string compressed;
  snappy::Compress(uncompressed.data(), uncompressed.size(), &compressed);
  return compressed;
}

/* Decompress an STL string using snappy and return the original data. */
std::string
c_snappy_string_decompress(const std::string& compressed)
{
  std::string uncompressed;
  snappy::Uncompress(compressed.data(), compressed.size(), &uncompressed);
  return uncompressed;
}

std::string
c_snappy_cat(const std::string& str1, const std::string& str2)
{
  std::string decompressed1 = c_snappy_string_decompress(str1);
  std::string decompressed2 = c_snappy_string_decompress(str2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_snappy_string_compress(decompressed);
  return recompressed;
}

};

#endif