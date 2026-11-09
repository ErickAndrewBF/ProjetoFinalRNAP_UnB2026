#ifndef SHARED_KDTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP
#define SHARED_KDTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP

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
#include <vector>

#include "customlib/shared_compressed_distances.hpp"
#include "third_party/tqdm/tqdm.hpp"

using namespace std;
using namespace compressed_distances;

namespace shared_bktree_templates {

// Node structure for the BK-Tree
struct Node
{
  string word;
  int label;
  unordered_map<int, Node*> children;
  Node(const std::string& word_, int label_)
    : word(word_)
    , label(label_)
  {
  }
};

class BKTree
{
private:
  int precision = 2;
  std::function<std::string(std::string)> compression_fun;
  std::function<std::string(std::string, std::string)> cat_fun;
  std::function<double(double, double, double)> distance_fun;

protected:
Node* root = nullptr;

public:
  BKTree(std::string distance_name,
         std::function<std::string(std::string)> compression_fun_,
         std::function<std::string(std::string, std::string)> cat_fun_,
         int precision_ = 2)
    : precision(precision_)
    , compression_fun(compression_fun_)
    , cat_fun(cat_fun_)
    , distance_fun(nullptr)
    , root(nullptr)
  {
    this->set_distance(distance_name);
  }

  void create(std::vector<std::string>& data, std::vector<int>& labels)
  {
    for (auto i : tq::trange(labels.size()))
      this->insert(data[i], labels[i]);
  }

  // Searches for k-nearest neighbors of a given word
  vector<pair<string, int>> search(const string& query, size_t k)
  {
    auto word = query;
    priority_queue<pair<int, Node*>> pq;
    int allThreads = omp_get_num_threads();

    searchHelper(root, word, k, pq, allThreads);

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
  void searchHelper(Node* node,
                    const string& word,
                    size_t k,
                    priority_queue<pair<int, Node*>>& pq,
                    int threadsLeft)
  {
    auto distance = this->distance(node->word, word);
    if (pq.size() < k) {
      pq.push({ distance, node });
    } else if (distance < pq.top().first) {
      pq.pop();
      pq.push({ distance, node });
    }

    int start = distance - k;
    start = (start >= 0) ? start : 0;
    int end = distance + k;

    for (auto& child : node->children) {
      if (start <= child.first && child.first <= end) {
        searchHelper(child.second, word, k, pq, threadsLeft / 2);
      }
    }

    // Parallelize the loop that traverses children
//    std::for_each(
//          // std::execution::par_unseq,
//          node->children.begin(),
//          node->children.end(),
//          [&](const auto& child) {
//            if (child.first >= start && child.first <= end) {
//              searchHelper(child.second, word, k, pq, threadsLeft / 2);
//            }
//      });
  }

protected:
  // Recursive function to insert a word into the BK-Tree
  void insertHelper(Node* node, const string& word, int label)
  {
    auto distance = this->distance(node->word, word);
    //    std::cout << "Inserting node -> d = " << distance << std::endl;
    //    std::cout.flush();
    if (node->children.find(distance) == node->children.end()) {
      node->children[distance] = new Node(word, label);
    } else {
      insertHelper(node->children[distance], word, label);
    }
  }

  // Inserts a word into the BK-Tree
  void insert(const string& word, int label)
  {
    if (root == nullptr) {
      root = new Node(word, label);
    } else {
      insertHelper(root, word, label);
    }
  }

  // Custom hash function for floats with precision
  int floatToIntHash(float f) const
  {
    const float factor = pow(10, this->precision);
    float roundedValue = factor * roundf(f * factor) / factor;
    // int intVal = *(reinterpret_cast<int*>(&roundedValue));
    int intVal = static_cast<int>(roundedValue);
    return std::hash<int>{}(intVal);
  }

  // Calculate compressed distance between two compressed strings
  float distance(const string& compressed_string1,
                 const string& compressed_string2) const
  {
    std::string joined = cat_fun(compressed_string1, compressed_string2);
    float len_test = (float)compressed_string1.size();
    float len_d = (float)compressed_string2.size();
    float len_joined = (float)joined.size();
    float distance = this->distance_fun(len_test, len_d, len_joined);

    int d = this->floatToIntHash(distance);

    //    std::cout << "computed distance -> d = " << d << " a=>" << distance
    //              << std::endl;
    // std::cout.flush();
    return d;
  }

  void set_distance(string distance_name)
  {
    this->distance_fun = get_distance_function_by_name(distance_name);
  }
}; // END CLASS
}; // END NAMESPACE

#endif

// int main() {
//     // Sample dataset of strings
//     vector<string> dataset = {
//         "hello world",
//         "this is a test",
//         "machine learning is fun",
//         "programming is exciting",
//         "vector space models are useful"
//     };
//
//     // Construct the LSH hash table
//     int num_buckets = 10; // Number of hash buckets (adjust for desired
//     trade-off between accuracy and memory usage) LSHHashTable
//     hash_table(num_buckets);
//
//     // Insert data points into the hash table
//     for (size_t i = 0; i < dataset.size(); ++i) {
//         hash_table.insert(dataset[i], i);
//     }
//
//     // Perform a nearest neighbor query
//     string query = "machine learning";
//     int k = 3; // Number of nearest neighbors to recover
//     vector<pair<string, int>> results = hash_table.query(query, k);
//
//     // Output the nearest neighbors
//     cout << "Nearest neighbors to \"" << query << "\" (k=" << k << "):" <<
//     endl; for (const auto& result : results) {
//         cout << result.first << " (Levenshtein distance: " << result.second
//         << ")" << endl;
//     }
//
//     return 0;
// }
