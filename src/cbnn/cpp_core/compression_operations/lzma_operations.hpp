#ifndef STRING_COMPRESSORS_LZMA_HPP
#define STRING_COMPRESSORS_LZMA_HPP

#pragma once

#include <bit>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <string>

#define LZMA_IMPLEMENTATION
#include "third_party/lzma/lzma.h"

namespace lzma_compression_operations {

std::string
c_lzma_string_compress(const std::string& str)
{
    if (str.empty()) return {};
    
    size_t src_size = str.size();
    
    // CORREÇÃO (Prevenção de Buffer Overflow): LZMA adiciona cabeçalhos substanciais.
    // Alocamos o dobro do tamanho original + 1024 bytes de segurança para evitar falhas de memória (Segfaults).
    size_t max_out = (src_size * 2) + 1024; 
    std::vector<uint8_t> out_buf(max_out);

    size_t out_sz = max_out;
    int res = lzma_compress(out_buf.data(), &out_sz, reinterpret_cast<const uint8_t*>(str.data()), src_size);
    
    std::string result;
    
    // CORREÇÃO (Fallback RAW): Se ocorrer falha no motor LZMA ou se o overhead do cabeçalho
    // tornar o arquivo maior que o original, o sistema reverte para texto plano.
    if (res != 0 || out_sz >= src_size) {
        result.resize(1 + sizeof(uint64_t) + src_size);
        result[0] = 0; // FLAG: 0 = RAW
        uint64_t orig_size = static_cast<uint64_t>(src_size);
        memcpy(&result[1], &orig_size, sizeof(uint64_t));
        memcpy(&result[1 + sizeof(uint64_t)], str.data(), src_size);
    } else {
        result.resize(1 + sizeof(uint64_t) + out_sz);
        result[0] = 1; // FLAG: 1 = COMPRIMIDO
        uint64_t orig_size = static_cast<uint64_t>(src_size);
        memcpy(&result[1], &orig_size, sizeof(uint64_t));
        memcpy(&result[1 + sizeof(uint64_t)], out_buf.data(), out_sz);
    }
    
    return result;
}

std::string
c_lzma_string_decompress(const std::string& str)
{
    if (str.size() < 1 + sizeof(uint64_t)) {
        return std::string();
    }
    
    char flag = str[0];
    uint64_t orig_sz;
    memcpy(&orig_sz, str.data() + 1, sizeof(uint64_t));

    if (orig_sz == 0) return std::string();

    const uint8_t* payload = reinterpret_cast<const uint8_t*>(str.data() + 1 + sizeof(uint64_t));
    size_t payload_sz = str.size() - 1 - sizeof(uint64_t);

    if (flag == 0) {
        return std::string(reinterpret_cast<const char*>(payload), payload_sz);
    } else {
        std::vector<uint8_t> out_buf(orig_sz);
        size_t out_sz = orig_sz;
        size_t comp_sz_in_out = payload_sz;

        int res = lzma_uncompress(out_buf.data(), &out_sz, payload, &comp_sz_in_out);
        
        if (res != 0) {
            throw std::runtime_error("LZMA decompression failed");
        }
        return std::string(reinterpret_cast<char*>(out_buf.data()), out_sz);
    }
}

std::string
c_lzma_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_lzma_string_decompress(compressed1);
  std::string decompressed2 = c_lzma_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  return c_lzma_string_compress(decompressed);
}

};

#endif