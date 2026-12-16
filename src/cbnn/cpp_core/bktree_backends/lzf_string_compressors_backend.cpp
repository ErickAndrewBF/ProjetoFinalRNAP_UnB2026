

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/lzf_operations.hpp"

using namespace lzf_compression_operations;

class LzfBKTree : public AbstractBKTree
{
public:
  LzfBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_lzf_string_compress, c_lzf_cat)
  {
  }

  ~LzfBKTree() {}
};