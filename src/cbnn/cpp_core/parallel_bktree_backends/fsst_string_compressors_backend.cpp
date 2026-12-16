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
#include "compression_operations/fsst_operations.hpp"

using namespace fsst_compression_operations;

class ParallelFsstBKTree : public AbstractParallelBKTree
{
public:
  ParallelFsstBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_fsst_string_compress,
                             c_fsst_cat)
  {
  }

  ~ParallelFsstBKTree() {}
};