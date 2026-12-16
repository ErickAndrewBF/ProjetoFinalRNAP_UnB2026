

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/lz4_operations.hpp"

using namespace lz4_compression_operations;

class LZ4BKTree : public AbstractBKTree
{
public:
  LZ4BKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_lz4_string_compress, c_lz4_cat)
  {
  }

  ~LZ4BKTree() {}
};