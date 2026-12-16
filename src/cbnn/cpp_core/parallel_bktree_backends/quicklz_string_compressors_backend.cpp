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
#include "compression_operations/quicklz_operations.hpp"

using namespace quicklz_compression_operations;

class ParallelQuicklzBKTree : public AbstractParallelBKTree
{
public:
  ParallelQuicklzBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_quicklz_string_compress,
                             c_quicklz_cat)
  {
  }

  ~ParallelQuicklzBKTree() {}
};