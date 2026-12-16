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
#include "compression_operations/brotli_operations.hpp"

using namespace brotli_compression_operations;

class ParallelBrotliBKTree : public AbstractParallelBKTree
{
public:
  ParallelBrotliBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_brotli_string_compress,
                             c_brotli_cat)
  {
  }

  ~ParallelBrotliBKTree() {}
};