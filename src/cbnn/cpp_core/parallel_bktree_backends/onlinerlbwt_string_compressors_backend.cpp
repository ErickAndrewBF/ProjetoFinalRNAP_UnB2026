#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

#pragma once

#include "parallel_bktree_backends/abstract_parallel_bktree_backend.hpp"
#include "compression_operations/onlinerlbwt_operations.hpp"

using namespace onlinerlbwt_compression_operations;

class ParallelOnlineRLBWTBKTree : public AbstractParallelBKTree
{
public:
  ParallelOnlineRLBWTBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_onlinerlbwt_string_compress,
                             c_onlinerlbwt_cat)
  {
  }

  ~ParallelOnlineRLBWTBKTree() {}
};