

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/fse_operations.hpp"

using namespace fse_compression_operations;

class FseBKTree : public AbstractBKTree
{
public:
  FseBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_fse_string_compress, c_fse_cat)
  {
  }

  ~FseBKTree() {}
};