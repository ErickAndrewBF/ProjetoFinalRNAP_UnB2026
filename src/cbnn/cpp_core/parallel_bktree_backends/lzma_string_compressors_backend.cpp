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
#include "compression_operations/lzma_operations.hpp"

using namespace lzma_compression_operations;

class ParallelLzmaBKTree : public AbstractParallelBKTree
{
public:
  ParallelLzmaBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_lzma_string_compress,
                             c_lzma_cat)
  {
  }

  ~ParallelLzmaBKTree() {}
};