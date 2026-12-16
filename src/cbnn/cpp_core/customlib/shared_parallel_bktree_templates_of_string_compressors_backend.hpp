#ifndef SHARED_PARALLEL_BKTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP
#define SHARED_PARALLEL_BKTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP

#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <execution>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <omp.h>
#include <queue>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "customlib/shared_bktree_templates_of_string_compressors_backend.hpp"
#include "customlib/shared_compressed_distances.hpp"
#include "third_party/tqdm/tqdm.hpp"

using namespace std;
using namespace compressed_distances;
using namespace shared_bktree_templates;

namespace shared_bktree_templates {

class ParallelBKTree : public BKTree
{
private:
  size_t num_threads;

public:
  ParallelBKTree(std::string distance_name,
                 std::function<std::string(std::string)> compression_fun_,
                 std::function<std::string(std::string, std::string)> cat_fun_,
                 size_t num_threads_,
                 int precision_ = 2)
    : BKTree(distance_name, compression_fun_, cat_fun_, precision_)
    , num_threads(num_threads_)
  {
    this->set_distance(distance_name);
  }

  ~ParallelBKTree() {}

  // Searches for k-nearest neighbors of a given word
  vector<pair<string, int>> search(const string& query, size_t k)
  {
    // New parallel
    priority_queue<pair<int, Node*>> pq;

    knn_search_parallel(root, query, k, pq);

    // same
    vector<pair<string, int>> result;
    while (!pq.empty()) {
      result.push_back({ pq.top().second->word, pq.top().second->label });
      pq.pop();
    }
    reverse(result.begin(), result.end()); // Reverse to get nearest first
    return result;
  }

private:
  // Recursive function to search for k-nearest neighbors
  void knn_search_parallel(Node* node,
                           const string& word,
                           size_t k,
                           priority_queue<pair<int, Node*>>& pq)
  {
    if (node == nullptr)
      return; // Add a null check for safety

    auto distance = this->distance(node->word, word);

#pragma omp critical
    {
      pq.push({ distance, node });
      if (pq.size() > k)
        pq.pop();
    }

    int min_dist = distance - k;
    int max_dist = distance + k;

    std::vector<Node*> to_visit;
    for (auto& child : node->children) {
      if (child.first >= min_dist && child.first <= max_dist) {
        to_visit.push_back(child.second);
      }
    }

    omp_set_dynamic(0);
    omp_set_num_threads(this->num_threads);
#pragma omp parallel for
    for (size_t i = 0; i < to_visit.size(); ++i) {
      knn_search_parallel(to_visit[i], word, k, pq);
    }

    //    #pragma omp taskwait
  }
}; // END CLASS
}; // END NAMESPACE

#endif // SHARED_PARALLEL_BKTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP
