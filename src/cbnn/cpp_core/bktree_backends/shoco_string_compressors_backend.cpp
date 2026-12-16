

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/shoco_operations.hpp"

using namespace shoco_compression_operations;

class ShocoBKTree : public AbstractBKTree
{
public:
  ShocoBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_shoco_string_compress, c_shoco_cat)
  {
  }

  ~ShocoBKTree() {}
};