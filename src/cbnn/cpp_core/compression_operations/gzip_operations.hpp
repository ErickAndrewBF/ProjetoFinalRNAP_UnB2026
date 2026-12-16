#ifndef STRING_COMPRESSORS_GZIP_HPP
#define STRING_COMPRESSORS_GZIP_HPP

#pragma once

#include <bit>
#include <zlib.h>
#include <vector>
#include <string>

namespace gzip_compression_operations {

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using gzip with given compression level and
    return* the binary data. */
std::string
c_gzip_string_compress(const std::string& str)
{
    if (str.empty()) {
        return std::string();
    }
    
    z_stream strm;
    strm.zalloc = Z_NULL;
    strm.zfree = Z_NULL;
    strm.opaque = Z_NULL;
    
    // Initialize deflate with gzip format
    if (deflateInit2(&strm, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 16 + MAX_WBITS, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("deflateInit2 failed");
    }
    
    strm.next_in = (Bytef*)str.data();
    strm.avail_in = str.size();
    
    std::vector<unsigned char> buffer;
    buffer.resize(1024);
    
    std::string result;
    int ret;
    
    do {
        strm.next_out = buffer.data();
        strm.avail_out = buffer.size();
        
        ret = deflate(&strm, Z_FINISH);
        if (ret == Z_STREAM_ERROR) {
            deflateEnd(&strm);
            throw std::runtime_error("deflate failed");
        }
        
        int have = buffer.size() - strm.avail_out;
        result.append((char*)buffer.data(), have);
    } while (strm.avail_out == 0);
    
    deflateEnd(&strm);
    return result;
}

/* Decompress an STL string using gzip and return the original data. */
std::string
c_gzip_string_decompress(const std::string& str)
{
    if (str.empty()) {
        return std::string();
    }
    
    z_stream strm;
    strm.zalloc = Z_NULL;
    strm.zfree = Z_NULL;
    strm.opaque = Z_NULL;
    strm.avail_in = 0;
    strm.next_in = Z_NULL;
    
    // Initialize inflate with gzip format
    if (inflateInit2(&strm, 16 + MAX_WBITS) != Z_OK) {
        throw std::runtime_error("inflateInit2 failed");
    }
    
    strm.next_in = (Bytef*)str.data();
    strm.avail_in = str.size();
    
    std::vector<unsigned char> buffer;
    buffer.resize(1024);
    
    std::string result;
    int ret;
    
    do {
        strm.next_out = buffer.data();
        strm.avail_out = buffer.size();
        
        ret = inflate(&strm, Z_NO_FLUSH);
        if (ret == Z_STREAM_ERROR) {
            inflateEnd(&strm);
            throw std::runtime_error("inflate failed");
        }
        
        int have = buffer.size() - strm.avail_out;
        result.append((char*)buffer.data(), have);
    } while (strm.avail_out == 0);
    
    inflateEnd(&strm);
    return result;
}

std::string
c_gzip_cat(const std::string& compressed1, const std::string& compressed2)
{
  std::string decompressed1 = c_gzip_string_decompress(compressed1);
  std::string decompressed2 = c_gzip_string_decompress(compressed2);
  std::string decompressed = decompressed1 + " " + decompressed2;
  std::string recompressed = c_gzip_string_compress(decompressed);
  return recompressed;
}

};

#endif