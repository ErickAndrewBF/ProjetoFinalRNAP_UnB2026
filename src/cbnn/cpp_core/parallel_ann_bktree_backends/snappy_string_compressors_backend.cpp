#pragma once

#include "compression_operations/snappy_operations.hpp"
#include "parallel_ann_bktree_backends/abstract_parallel_ann_bktree_backend.hpp"

using namespace snappy_compression_operations;

class ParallelANNSnappyBKTree : public AbstractParallelANNBKTree
{
public:
  ParallelANNSnappyBKTree(string distance_name, size_t k, size_t threads)
    : AbstractParallelANNBKTree(distance_name,
                             k,
                             threads,
                             c_snappy_string_compress,
                             c_snappy_cat)
  {
  }

  ~ParallelANNSnappyBKTree() {}
};