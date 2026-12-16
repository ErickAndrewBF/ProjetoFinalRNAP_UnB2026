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
#include "compression_operations/fse_operations.hpp"

using namespace fse_compression_operations;

class ParallelFseBKTree : public AbstractParallelBKTree
{
public:
  ParallelFseBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_fse_string_compress,
                             c_fse_cat)
  {
  }

  ~ParallelFseBKTree() {}
};