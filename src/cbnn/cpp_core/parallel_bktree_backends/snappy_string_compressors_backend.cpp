#pragma once

#include "compression_operations/snappy_operations.hpp"
#include "parallel_bktree_backends/abstract_parallel_bktree_backend.hpp"

using namespace snappy_compression_operations;

class ParallelSnappyBKTree : public AbstractParallelBKTree
{
public:
  ParallelSnappyBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelBKTree(distance_name,
                             k,
                             threads,
                             c_snappy_string_compress,
                             c_snappy_cat)
  {
  }

  ~ParallelSnappyBKTree() {}
};