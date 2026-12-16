

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/lzav_operations.hpp"

using namespace lzav_compression_operations;

class LzavBKTree : public AbstractBKTree
{
public:
  LzavBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_lzav_string_compress, c_lzav_cat)
  {
  }

  ~LzavBKTree() {}
};