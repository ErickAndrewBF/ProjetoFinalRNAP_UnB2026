#ifndef STRING_COMPRESSORS_HUFF0_HPP
#define STRING_COMPRESSORS_HUFF0_HPP

#pragma once

#include <bit>
#include <cstdint>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <string>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/fse_huff/huf.h"

using namespace bit_string_operations;

namespace huff0_compression_operations {

std::string
c_huff0_string_compress(const std::string& input)
{
    if (input.empty()) return {};
    
    size_t src_size = input.size();
    size_t max_csize = HUF_compressBound(src_size);
    std::vector<unsigned char> buf(max_csize);
    
    size_t cSize = HUF_compress(buf.data(), max_csize, input.data(), src_size);

    std::string result;
    
    // CORREÇÃO (Fallback RAW Inteligente): Se o texto for incompressível (ex: muito curto)
    // ou se o cabeçalho Huffman aumentar o tamanho do arquivo, descartamos a compressão.
    if (HUF_isError(cSize) || cSize == 0 || cSize >= src_size) {
        result.resize(1 + sizeof(uint32_t) + src_size);
        result[0] = 0; // FLAG: 0 = RAW
        uint32_t orig_size = static_cast<uint32_t>(src_size);
        memcpy(&result[1], &orig_size, sizeof(uint32_t));
        memcpy(&result[1 + sizeof(uint32_t)], input.data(), src_size);
    } else {
        result.resize(1 + sizeof(uint32_t) + cSize);
        result[0] = 1; // FLAG: 1 = COMPRIMIDO
        uint32_t orig_size = static_cast<uint32_t>(src_size);
        memcpy(&result[1], &orig_size, sizeof(uint32_t));
        memcpy(&result[1 + sizeof(uint32_t)], buf.data(), cSize);
    }
    
    return result;
}

std::string
c_huff0_string_decompress(const std::string& input)
{
    if (input.size() < 1 + sizeof(uint32_t)) {
        return std::string();
    }
    
    char flag = input[0];
    uint32_t orig_sz;
    memcpy(&orig_sz, input.data() + 1, sizeof(uint32_t));
    
    if (orig_sz == 0) return std::string();
    
    const unsigned char* payload = reinterpret_cast<const unsigned char*>(input.data() + 1 + sizeof(uint32_t));
    size_t payload_size = input.size() - 1 - sizeof(uint32_t);
    
    if (flag == 0) {
        // Estava armazenado em formato RAW
        return std::string(reinterpret_cast<const char*>(payload), payload_size);
    } else {
        std::vector<unsigned char> out(orig_sz);
        size_t dSize = HUF_decompress(out.data(), orig_sz, payload, payload_size);
        if (HUF_isError(dSize)) {
            throw std::runtime_error(std::string("HUF_decompress error: ") + HUF_getErrorName(dSize));
        }
        return std::string(reinterpret_cast<char*>(out.data()), dSize);
    }
}

std::string
c_huff0_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_huff0_string_decompress(compressed1);
  std::string decompressed2 = c_huff0_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  return c_huff0_string_compress(decompressed);
}

};
#endif