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

#include "compression_operations/zlib_operations.hpp"
#include "parallel_bktree_backends/abstract_parallel_bktree_backend.hpp"

using namespace std;
using namespace shared_bktree_templates;
using namespace zlib_compression_operations;

class ParallelZLibBKTree : public AbstractParallelBKTree
{
public:
  ParallelZLibBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_zlib_string_compress,
                             c_zlib_cat)
  {
  }

  ~ParallelZLibBKTree() {}
};