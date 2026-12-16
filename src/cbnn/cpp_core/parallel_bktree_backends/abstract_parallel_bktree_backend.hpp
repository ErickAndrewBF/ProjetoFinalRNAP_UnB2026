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

#include "customlib/shared_compressed_distances.hpp"
#include "customlib/shared_parallel_bktree_templates_of_string_compressors_backend.hpp"
#include "third_party/tqdm/tqdm.hpp"

using namespace std;
using namespace shared_bktree_templates;

class AbstractParallelBKTree
{
private:
  ParallelBKTree kdtree;
  int k;
  function<string(string)> compression_fun;

protected:
  AbstractParallelBKTree(const string distance_name,
                         int k_,
                         size_t num_threads_,
                         function<string(string)> compression_fun_,
                         function<string(string, string)> cat_fun_)
    : kdtree(distance_name, compression_fun_, cat_fun_, num_threads_)
    , k(k_)
    , compression_fun(compression_fun_)
  {
  }

public:
  void fit(vector<string>& data, vector<int>& labels)
  {
    vector<string> compressed(data.size());
    transform(data.begin(), data.end(), compressed.begin(), compression_fun);
    kdtree.create(compressed, labels);
  }

  vector<int> predict(const string& data)
  {
    vector<pair<string, int>> predicted_tuples =
      kdtree.search(compression_fun(data), k);
    vector<int> predicted_labels(predicted_tuples.size());
    transform(predicted_tuples.begin(),
              predicted_tuples.end(),
              predicted_labels.begin(),
              [](const pair<string, int>& p) { return p.second; });
    return predicted_labels;
  }

  // NUEVO MÉTODO: Predicción múltiple de K para acelerar validación cruzada
  std::unordered_map<int, int> predict_multiple(const string& data, const vector<int>& k_values)
  {
    // 1. Buscamos cuál es el K más grande en la lista (ej. 11)
    int max_k = *std::max_element(k_values.begin(), k_values.end());
    
    // 2. Buscamos en el árbol UNA SOLA VEZ
    vector<pair<string, int>> neighbors = kdtree.search(compression_fun(data), max_k);
    
    // 3. Diccionario de respuestas {k: label}
    std::unordered_map<int, int> predictions;
    
    for (int current_k : k_values) {
      std::unordered_map<int, int> label_counts;
      int best_label = -1;
      int max_votes = -1;
      
      // Limitamos el voto solo a los primeros 'current_k' vecinos
      int limit = std::min((int)neighbors.size(), current_k);
      for (int i = 0; i < limit; ++i) {
        int lbl = neighbors[i].second;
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

  ~AbstractParallelBKTree() {}
};