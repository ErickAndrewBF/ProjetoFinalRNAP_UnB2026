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
#include "compression_operations/shoco_operations.hpp"

using namespace shoco_compression_operations;

class ParallelShocoBKTree : public AbstractParallelBKTree
{
public:
  ParallelShocoBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_shoco_string_compress,
                             c_shoco_cat)
  {
  }

  ~ParallelShocoBKTree() {}
};