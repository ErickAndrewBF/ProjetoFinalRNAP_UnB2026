

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/smaz_operations.hpp"

using namespace smaz_compression_operations;

class SmazBKTree : public AbstractBKTree
{
public:
  SmazBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_smaz_string_compress, c_smaz_cat)
  {
  }

  ~SmazBKTree() {}
};