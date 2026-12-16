

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/gzip_operations.hpp"

using namespace gzip_compression_operations;

class GZipBKTree : public AbstractBKTree
{
public:
  GZipBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_gzip_string_compress, c_gzip_cat)
  {
  }

  ~GZipBKTree() {}
};