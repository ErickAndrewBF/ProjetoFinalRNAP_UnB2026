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
#include "compression_operations/lzf_operations.hpp"

using namespace lzf_compression_operations;

class ParallelLzfBKTree : public AbstractParallelBKTree
{
public:
  ParallelLzfBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_lzf_string_compress,
                             c_lzf_cat)
  {
  }

  ~ParallelLzfBKTree() {}
};