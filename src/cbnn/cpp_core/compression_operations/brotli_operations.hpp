#ifndef STRING_COMPRESSORS_BROTLI_HPP
#define STRING_COMPRESSORS_BROTLI_HPP

#pragma once

#include <bit>

#include "third_party/brotli/compress.hpp"
#include "third_party/brotli/decompress.hpp"

namespace brotli_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using brotli with given compression level and
    return* the binary data. */
std::string
c_brotli_string_compress(const std::string& str)
{
    std::string compressed_data = brotli::compress(str);
    return compressed_data;
}

/* Decompress an STL string using brotli and return the original data. */
std::string
c_brotli_string_decompress(const std::string& str)
{
    std::string decompressed_data = brotli::decompress(str);
    return decompressed_data;
}

std::string
c_brotli_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_brotli_string_decompress(compressed1);
  std::string decompressed2 = c_brotli_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_brotli_string_compress(decompressed);
  return recompressed;
}

};

#endif