

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/quicklz_operations.hpp"

using namespace quicklz_compression_operations;

class QuicklzBKTree : public AbstractBKTree
{
public:
  QuicklzBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_quicklz_string_compress, c_quicklz_cat)
  {
  }

  ~QuicklzBKTree() {}
};