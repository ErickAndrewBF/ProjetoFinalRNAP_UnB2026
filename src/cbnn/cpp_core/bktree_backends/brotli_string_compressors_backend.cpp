

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/brotli_operations.hpp"

using namespace brotli_compression_operations;

class BrotliBKTree : public AbstractBKTree
{
public:
  BrotliBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_brotli_string_compress, c_brotli_cat)
  {
  }

  ~BrotliBKTree() {}
};