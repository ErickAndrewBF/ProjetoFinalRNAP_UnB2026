

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/zstd_operations.hpp"

using namespace zstd_compression_operations;

class ZstdBKTree : public AbstractBKTree
{
public:
  ZstdBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_zstd_string_compress, c_zstd_cat)
  {
  }

  ~ZstdBKTree() {}
};