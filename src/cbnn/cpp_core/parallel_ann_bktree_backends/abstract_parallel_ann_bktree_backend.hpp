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

#include "customlib/shared_bktree_templates_of_string_compressors_backend.hpp"
#include "customlib/shared_brute_force_templates_of_string_compressors.hpp"
#include "customlib/shared_compressed_distances.hpp"
#include "third_party/tqdm/tqdm.hpp"

using namespace std;
using namespace shared_bktree_templates;

class AbstractParallelANNBKTree
{
private:
  size_t threads;
  size_t k;
  std::string distance_name;
  std::function<std::string(std::string)> compression_fun;
  std::function<double(double, double, double)> distance_fun;
  std::function<std::string(std::string, std::string)> cat_fun;
  std::vector<BKTree> bktrees;

protected:
  AbstractParallelANNBKTree(const string distance_name_,
                         int k_,
                         size_t num_threads_,
                         function<string(string)> compression_fun_,
                         function<string(string, string)> cat_fun_)
    : threads(num_threads_)
    , k(k_)
    , distance_name(distance_name_)
    , compression_fun(compression_fun_)
    , distance_fun(nullptr)
    , cat_fun(cat_fun_)
  {
    this->distance_fun = get_distance_function_by_name(distance_name);
  }

private:
template<typename T>
  std::vector<std::vector<T>> split_vector_into_chunks(
    const std::vector<T>& data,
    size_t num_chunks)
  {
    size_t all_members = data.size();
    size_t cols = all_members / num_chunks;
    vector<vector<T>> chunks(num_chunks, vector<T>(cols));
    #pragma omp parallel for
    for (size_t i = 0; i < all_members; ++i) {
        #pragma omp critical
        chunks[i % num_chunks][i / num_chunks] = data[i];
    }
    return chunks;
  }

  template<typename T>
  std::vector<T> join_chunks_into_single_vector(
    const std::vector<std::vector<T>>& nestedVector)
  {
    std::vector<T> result;
    for (const auto& innerVec : nestedVector) {
      for (const auto& pair : innerVec) {
        result.push_back(pair);
      }
    }
    return result;
  }

  std::vector<size_t> get_indices_of_lowest_k_distances(
    const std::vector<float>& distances,
    size_t k)
  {
    std::vector<size_t> indexes(distances.size());
    std::iota(indexes.begin(), indexes.end(), 0);

    // Partial sort the indexes based on the corresponding values in indexes
    std::partial_sort(std::execution::par_unseq,
                      indexes.begin(),
                      indexes.begin() + k,
                      indexes.end(),
                      [&distances](size_t i1, size_t i2) {
                        return distances[i1] < distances[i2];
                      });

    std::vector<size_t> first_k_elements =
      std::vector<size_t>(indexes.begin(), indexes.begin() + k);
    return first_k_elements;
  }


public:
  void fit(std::vector<std::string>& data, std::vector<int>& labels)
  {
    std::vector<std::string> compressed(data.size());
    std::transform(std::execution::par_unseq,
                   data.begin(),
                   data.end(),
                   compressed.begin(),
                   this->compression_fun);

    omp_set_dynamic(0);
    omp_set_num_threads(this->threads);

    std::vector<std::vector<string>> string_chunks =
      split_vector_into_chunks(compressed, this->threads);
    std::vector<std::vector<int>> label_chunks =
      split_vector_into_chunks(labels, this->threads);

    for (size_t i = 0; i < this->threads; ++i) {
      BKTree bktree(distance_name, this->compression_fun, this->cat_fun);
      bktree.create(string_chunks[i], label_chunks[i]);
      this->bktrees.push_back(bktree);
    }
  }

  vector<int> predict(std::string data)
  {
    std::string compressed_string = this->compression_fun(data);

    std::vector<vector<pair<string, int>>> per_threads_results(this->threads);
    size_t i = 0;
    auto bk_trees = this->bktrees;
    #pragma omp parallel for private(i) shared(bk_trees)
    for (i = 0; i < this->threads; ++i) {
      BKTree bktree = bk_trees[i];
      vector<pair<string, int>> predicted =
        bktree.search(compressed_string, this->k + 1);
      per_threads_results[i] = predicted;
    }

    std::vector<std::pair<std::string, int>> concatenated_tuples =
      join_chunks_into_single_vector(per_threads_results);

    std::vector<std::string> nearest_strings(concatenated_tuples.size());
    transform(concatenated_tuples.begin(),
              concatenated_tuples.end(),
              nearest_strings.begin(),
              [](const pair<string, int>& p) { return p.first; });
    std::vector<int> nearest_labels(concatenated_tuples.size());
    transform(concatenated_tuples.begin(),
              concatenated_tuples.end(),
              nearest_labels.begin(),
              [](const pair<string, int>& p) { return p.second; });

    vector<float> distances =
      shared_templates::generic_compute_distances(compressed_string,
                                                  nearest_strings,
                                                  this->distance_fun,
                                                  this->cat_fun,
                                                  this->compression_fun,
                                                  static_cast<int>(this->threads));

    std::vector<size_t> k_indexes =
      get_indices_of_lowest_k_distances(distances, this->k);

    vector<pair<string, int>> predicted_tuples(k_indexes.size());
    #pragma omp parallel for shared(concatenated_tuples, k_indexes) private(i)
    for (i = 0; i < k_indexes.size(); ++i) {
      size_t index = k_indexes[i];
      predicted_tuples[i] = concatenated_tuples[index];
    }

//     BKTree kdtree(this->distance_name, this->compression_fun, this->cat_fun);
//     kdtree.create(nearest_strings, nearest_labels);
//     vector<pair<string, int>> predicted_tuples =
//        kdtree.search(compressed_string, this->k);

    std::vector<int> predicted_labels(predicted_tuples.size());
    transform(predicted_tuples.begin(),
              predicted_tuples.end(),
              predicted_labels.begin(),
              [](const pair<string, int>& p) { return p.second; });

    return predicted_labels;
  }

  // NUEVO MÉTODO PARA ANN PARALELO
  std::unordered_map<int, int> predict_multiple(std::string data, const std::vector<int>& k_values)
  {
    int max_k = *std::max_element(k_values.begin(), k_values.end());
    std::string compressed_string = this->compression_fun(data);

    std::vector<vector<pair<string, int>>> per_threads_results(this->threads);
    size_t i = 0;
    auto bk_trees = this->bktrees;
    
    #pragma omp parallel for private(i) shared(bk_trees)
    for (i = 0; i < this->threads; ++i) {
      BKTree bktree = bk_trees[i];
      // Buscamos en cada sub-árbol usando max_k
      vector<pair<string, int>> predicted = bktree.search(compressed_string, max_k + 1);
      per_threads_results[i] = predicted;
    }

    std::vector<std::pair<std::string, int>> concatenated_tuples =
      join_chunks_into_single_vector(per_threads_results);

    std::vector<std::string> nearest_strings(concatenated_tuples.size());
    transform(concatenated_tuples.begin(), concatenated_tuples.end(), nearest_strings.begin(),
              [](const pair<string, int>& p) { return p.first; });

    vector<float> distances = shared_templates::generic_compute_distances(
      compressed_string, nearest_strings, this->distance_fun, this->cat_fun,
      this->compression_fun, static_cast<int>(this->threads));

    // Extraemos los vecinos hasta max_k
    std::vector<size_t> k_indexes = get_indices_of_lowest_k_distances(distances, max_k);

    vector<pair<string, int>> neighbors(k_indexes.size());
    #pragma omp parallel for shared(concatenated_tuples, k_indexes) private(i)
    for (i = 0; i < k_indexes.size(); ++i) {
      neighbors[i] = concatenated_tuples[k_indexes[i]];
    }

    // Calculamos las mayorías para cada K
    std::unordered_map<int, int> predictions;
    for (int current_k : k_values) {
      std::unordered_map<int, int> label_counts;
      int best_label = -1;
      int max_votes = -1;
      
      int limit = std::min((int)neighbors.size(), current_k);
      for (int j = 0; j < limit; ++j) {
        int lbl = neighbors[j].second;
        label_counts[lbl]++;
        if (label_counts[lbl] > max_votes) {
          max_votes = label_counts[lbl];
          best_label = lbl;
        }
      }
      predictions[current_k] = best_label;
    }
    return predictions;
  }

  ~AbstractParallelANNBKTree() {}
};