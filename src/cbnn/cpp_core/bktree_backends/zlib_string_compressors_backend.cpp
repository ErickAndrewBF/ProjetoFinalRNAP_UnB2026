

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/zlib_operations.hpp"

using namespace zlib_compression_operations;

class ZLibBKTree : public AbstractBKTree
{
public:
  ZLibBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_zlib_string_compress, c_zlib_cat)
  {
  }

  ~ZLibBKTree() {}
};