

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/huff0_operations.hpp"

using namespace huff0_compression_operations;

class Huff0BKTree : public AbstractBKTree
{
public:
  Huff0BKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_huff0_string_compress, c_huff0_cat)
  {
  }

  ~Huff0BKTree() {}
};