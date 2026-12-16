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
#include "compression_operations/huff0_operations.hpp"

using namespace huff0_compression_operations;

class ParallelHuff0BKTree : public AbstractParallelBKTree
{
public:
  ParallelHuff0BKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_huff0_string_compress,
                             c_huff0_cat)
  {
  }

  ~ParallelHuff0BKTree() {}
};