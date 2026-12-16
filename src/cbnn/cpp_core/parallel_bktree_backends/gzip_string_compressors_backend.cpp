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
#include "compression_operations/gzip_operations.hpp"

using namespace gzip_compression_operations;

class ParallelGZipBKTree : public AbstractParallelBKTree
{
public:
  ParallelGZipBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_gzip_string_compress,
                             c_gzip_cat)
  {
  }

  ~ParallelGZipBKTree() {}
};