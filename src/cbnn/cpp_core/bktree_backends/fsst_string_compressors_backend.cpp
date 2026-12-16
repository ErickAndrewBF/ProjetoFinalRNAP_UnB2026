

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/fsst_operations.hpp"

using namespace fsst_compression_operations;

class FsstBKTree : public AbstractBKTree
{
public:
  FsstBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_fsst_string_compress, c_fsst_cat)
  {
  }

  ~FsstBKTree() {}
};