#ifndef STRING_COMPRESSORS_SHOCO_HPP
#define STRING_COMPRESSORS_SHOCO_HPP

#pragma once

#include <bit>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/quicklz/quicklz.h"

using namespace bit_string_operations;

namespace quicklz_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using quicklz with given compression level and
    return* the binary data. */
std::string
c_quicklz_string_compress(const std::string& input)
{
  if (input.empty()) {
        return std::string();
    }

    const char* src = input.data();
    size_t src_size = input.size();

    qlz_state_compress state_compress;
    memset(&state_compress, 0, sizeof(state_compress));

    size_t max_out = src_size + 400;
    std::vector<char> out_buf(max_out);

    int comp_size = qlz_compress(src, out_buf.data(), src_size, &state_compress);
    if (comp_size <= 0) {
        throw std::runtime_error("QuickLZ compression failed");
    }

    return std::string(out_buf.data(), comp_size);
}

/* Decompress an STL string using quicklz and return the original data. */
std::string
c_quicklz_string_decompress(const std::string& input)
{
  if (input.empty()) {
        return std::string();
    }

    const char* src = input.data();
    size_t comp_size = input.size();

    size_t decomp_size = qlz_size_decompressed(src);
    if (decomp_size == 0) {
        throw std::runtime_error("Invalid compressed data for QuickLZ");
    }

    std::vector<char> out_buf(decomp_size);

    qlz_state_decompress state_decompress;
    memset(&state_decompress, 0, sizeof(state_decompress));

    int dec_size = qlz_decompress(src, out_buf.data(), &state_decompress);
    if (dec_size != static_cast<int>(decomp_size)) {
        throw std::runtime_error("QuickLZ decompression failed");
    }

    return std::string(out_buf.data(), dec_size);
}

std::string
c_quicklz_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_quicklz_string_decompress(compressed1);
  std::string decompressed2 = c_quicklz_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_quicklz_string_compress(decompressed);
  return recompressed;
}

};

#endif