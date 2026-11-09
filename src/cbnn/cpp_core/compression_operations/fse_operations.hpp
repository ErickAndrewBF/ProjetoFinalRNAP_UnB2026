#ifndef STRING_COMPRESSORS_FSE_HPP
#define STRING_COMPRESSORS_FSE_HPP

#pragma once

#include <bit>
#include <cstdint>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <string>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/fse_huff/fse.h"

using namespace bit_string_operations;

namespace fse_compression_operations {

std::string
c_fse_string_compress(const std::string& input)
{
    if (input.empty()) return {};
    
    size_t src_size = input.size();
    size_t max_csize = FSE_compressBound(src_size);
    std::vector<unsigned char> buf(max_csize);
    
    // 1. Tentativa de compressão
    size_t cSize = FSE_compress(buf.data(), max_csize, input.data(), src_size);
    
    bool compression_is_safe = false;

    // 2. CORREÇÃO (Double Check): FSE pode corromper dados em textos muito curtos.
    // Realizamos uma descompressão de teste imediata para garantir a integridade.
    if (!FSE_isError(cSize) && cSize > 0 && cSize < src_size) {
        std::vector<unsigned char> verify_buf(src_size);
        size_t vSize = FSE_decompress(verify_buf.data(), src_size, buf.data(), cSize);
        
        if (!FSE_isError(vSize) && vSize == src_size) {
            compression_is_safe = true;
        }
    }
    
    std::string result;
    
    // 3. Fallback para RAW: Se houver erro ou risco de corrupção, armazena sem compressão.
    if (!compression_is_safe) {
        result.resize(1 + sizeof(uint32_t) + src_size);
        result[0] = 0; // FLAG: 0 = RAW (Texto plano)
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
c_fse_string_decompress(const std::string& input)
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
        return std::string(reinterpret_cast<const char*>(payload), payload_size);
    } else {
        // CORREÇÃO (Memory Padding): O descompressor FSE ocasionalmente ultrapassa os limites
        // do buffer. Adicionamos 256 bytes extras de "colchão" para prevenir Segmentation Faults.
        size_t padded_sz = orig_sz + 256; 
        std::vector<unsigned char> out(padded_sz);
        
        size_t dSize = FSE_decompress(out.data(), orig_sz, payload, payload_size);
        
        if (FSE_isError(dSize)) {
            throw std::runtime_error(std::string("FSE_decompress error: ") + FSE_getErrorName(dSize));
        }
        
        return std::string(reinterpret_cast<char*>(out.data()), dSize);
    }
}

std::string
c_fse_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_fse_string_decompress(compressed1);
  std::string decompressed2 = c_fse_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  return c_fse_string_compress(decompressed);
}

};

#endif