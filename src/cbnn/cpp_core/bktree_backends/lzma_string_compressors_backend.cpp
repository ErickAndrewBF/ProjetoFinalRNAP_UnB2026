

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/lzma_operations.hpp"

using namespace lzma_compression_operations;

class LzmaBKTree : public AbstractBKTree
{
public:
  LzmaBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_lzma_string_compress, c_lzma_cat)
  {
  }

  ~LzmaBKTree() {}
};