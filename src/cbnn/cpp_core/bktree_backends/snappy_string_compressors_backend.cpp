

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/snappy_operations.hpp"

using namespace snappy_compression_operations;

class SnappyBKTree : public AbstractBKTree
{
public:
  SnappyBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_snappy_string_compress, c_snappy_cat)
  {
  }

  ~SnappyBKTree() {}
};