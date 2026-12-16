#pragma once

#include "compression_operations/lz4_operations.hpp"
#include "parallel_bktree_backends/abstract_parallel_bktree_backend.hpp"

using namespace lz4_compression_operations;

class ParallelLz4BKTree : public AbstractParallelBKTree
{
public:
  ParallelLz4BKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_lz4_string_compress,
                             c_lz4_cat)
  {
  }

  ~ParallelLz4BKTree() {}
};