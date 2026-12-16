#include <algorithm>
#include <cmath>
#include <execution>
#include <functional>
#include <iostream>
#include <limits>
#include <omp.h>
#include <queue>
#include <random>
#include <string>
#include <vector>

#pragma once

#include "compression_operations/zstd_operations.hpp"
#include "parallel_bktree_backends/abstract_parallel_bktree_backend.hpp"

using namespace std;
using namespace shared_bktree_templates;
using namespace zstd_compression_operations;

class ParallelZstdBKTree : public AbstractParallelBKTree
{
public:
  ParallelZstdBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_zstd_string_compress,
                             c_zstd_cat)
  {
  }

  ~ParallelZstdBKTree() {}
};