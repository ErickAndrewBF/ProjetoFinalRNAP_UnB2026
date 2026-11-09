#ifndef STRING_COMPRESSORS_ONLINERLBWT_HPP
#define STRING_COMPRESSORS_ONLINERLBWT_HPP

#pragma once

#include <bit>
#include <iostream>
#include <sstream>

#include "customlib/shared_string_bit_operations.hpp"
#include "third_party/onlinerlbwt/DynRleForRlbwt.hpp"
#include "third_party/onlinerlbwt/OnlineRlbwt.hpp"

using namespace itmmti;

namespace onlinerlbwt_compression_operations {

using BTreeNodeT  = BTreeNode<32>;
using BtmNodeMT = BtmNodeM_StepCode<BTreeNodeT, 32>;
using BtmMInfoT = BtmMInfo_BlockVec<BtmNodeMT, 512>;
using BtmNodeST = BtmNodeS<BTreeNodeT, uint32_t, 8>;
using BtmSInfoT = BtmSInfo_BlockVec<BtmNodeST, 1024>;

using DynRleT = DynRleForRlbwt<WBitsBlockVec<1024>,Samples_Null,BtmMInfoT,BtmSInfoT>;

using Rlbwt = OnlineRlbwt<DynRleT>;

/** COMPRESSION-SPECIFIC IMPLEMENTATION FUNCTIONS **/
/** Compress a STL string using onlinerlbwt with given compression level and
    return* the binary data. */
std::string
c_onlinerlbwt_string_compress(const std::string& input)
{
    Rlbwt rlbwt(1);
    for (unsigned char c : input) rlbwt.extend(c);
    rlbwt.extend(rlbwt.getEm());
    std::string bwt;
    bwt.reserve(rlbwt.getLenWithEndmarker());
    for (uint64_t i = 0; i < rlbwt.getLenWithEndmarker(); ++i) {
        bwt.push_back(static_cast<char>(rlbwt[i]));
    }
    return bwt;
}

/* Decompress an STL string using onlinerlbwt and return the original data. */
std::string
c_onlinerlbwt_string_decompress(const std::string& input)
{
    Rlbwt rlbwt(static_cast<uint32_t>(input.size()));
    for (unsigned char c : input) rlbwt.extend(c);

    std::ostringstream oss;
    rlbwt.invert(oss);
    return oss.str();
}

std::string
c_onlinerlbwt_cat(const std::string& compressed1, const std::string& compressed2)
{
    std::string decompressed1 = c_onlinerlbwt_string_decompress(compressed1);
    std::string decompressed2 = c_onlinerlbwt_string_decompress(compressed2);
    std::string decompressed = decompressed1 + " " + decompressed2;
    std::string recompressed = c_onlinerlbwt_string_compress(decompressed);
    return recompressed;
}

};

#endif