

#pragma once

#include "bktree_backends/abstract_bktree_backend.hpp"
#include "compression_operations/onlinerlbwt_operations.hpp"

using namespace onlinerlbwt_compression_operations;

class OnlineRLBWTBKTree : public AbstractBKTree
{
public:
  OnlineRLBWTBKTree(const string& distance_name, int k)
    : AbstractBKTree(distance_name, k, c_onlinerlbwt_string_compress, c_onlinerlbwt_cat)
  {
  }

  ~OnlineRLBWTBKTree() {}
};