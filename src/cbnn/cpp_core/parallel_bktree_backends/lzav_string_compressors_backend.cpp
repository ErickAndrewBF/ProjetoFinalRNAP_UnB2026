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
#include "compression_operations/lzav_operations.hpp"

using namespace lzav_compression_operations;

class ParallelLzavBKTree : public AbstractParallelBKTree
{
public:
  ParallelLzavBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_lzav_string_compress,
                             c_lzav_cat)
  {
  }

  ~ParallelLzavBKTree() {}
};