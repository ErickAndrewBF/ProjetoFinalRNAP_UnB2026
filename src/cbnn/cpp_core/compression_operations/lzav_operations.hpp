#ifndef STRING_COMPRESSORS_LZAV_HPP
#define STRING_COMPRESSORS_LZAV_HPP

#pragma once

#include <bit>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/lzav/lzav_header_only.hpp"

using namespace bit_string_operations;

namespace lzav_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using lzav with given compression level and
    return* the binary data. */
std::string
c_lzav_string_compress(const std::string& str)
{
    std::ostringstream oss;
    write_uint16_to_ostringstream(static_cast<uint16_t>(str.size()), oss);
    int bound = lzav_compress_bound(static_cast<int>(str.size()));
    std::string comp;
    comp.resize(bound);
    int compressed_size = lzav_compress_default(str.data(), comp.data(), static_cast<int>(str.size()), bound);
    write_cstring_to_ostringstream(comp.data(), static_cast<std::size_t>(compressed_size), oss);
    return oss.str();
}

/* Decompress an STL string using lzav and return the original data. */
std::string
c_lzav_string_decompress(const std::string& str)
{
    std::istringstream iss(str);
    uint16_t orig_size = read_uint16_from_istringstream(iss);
    std::size_t comp_size = str.size() - 2;
    std::string comp = read_string_from_istringstream(iss, comp_size);
    std::string out;
    out.resize(orig_size);
    lzav_decompress(comp.data(), out.data(), static_cast<int>(comp_size), static_cast<int>(orig_size));
    return out;
}

std::string
c_lzav_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_lzav_string_decompress(compressed1);
  std::string decompressed2 = c_lzav_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_lzav_string_compress(decompressed);
  return recompressed;
}

};

#endif