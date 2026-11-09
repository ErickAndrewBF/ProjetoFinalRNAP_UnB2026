#ifndef SHARED_KDTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP
#define SHARED_KDTREE_TEMPLATES_OF_STRING_COMPRESSORS_BACKEND_HPP

#pragma once

#include <algorithm>
#include <cmath>
#include <execution>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

#include "customlib/shared_compressed_distances.hpp"

using namespace std;
using namespace compressed_distances;

namespace shared_kdtree_templates {

struct Node
{
  string point;
  int label;
  Node* left;
  Node* right;

  Node(const std::string& word_, int label_)
    : point(word_)
    , label(label_)
    , left(nullptr)
    , right(nullptr)
  {
  }
};

struct Neighbor
{
  Node point;
  int distance;

  Neighbor(string pt, int label, int dist)
    : point(pt, label)
    , distance(dist)
  {
  }

  bool operator<(const Neighbor& other) const
  {
    return distance < other.distance; // Min-heap based on distance
  }
};

class KDTree
{
private:
  int precision = 2;
  std::function<std::string(std::string)> compression_fun;
  std::function<std::string(std::string, std::string)> cat_fun;
  std::function<double(double, double, double)> distance_fun;
  Node* root = nullptr;

  // Helper function to build KDTree recursively
  Node* buildKDTree(vector<string>& points,
                    std::vector<int>& labels,
                    int depth,
                    int start,
                    int end)
  {
    if (start > end)
      return nullptr;

    int axis = depth % points[start].length(); // Dimensionality

    // Sort points based on current axis
    sort(
      points.begin() + start,
      points.begin() + end + 1,
      [axis](const string& a, const string& b) { return a[axis] < b[axis]; });

    int mid = start + (end - start) / 2;
    Node* node = new Node(points[mid], labels[mid]);
    node->left = buildKDTree(points, labels, depth + 1, start, mid - 1);
    node->right = buildKDTree(points, labels, depth + 1, mid + 1, end);

    return node;
  }

  // Helper function to perform nearest neighbor search recursively
  void nearestNeighborSearch(Node* node,
                             const string& target,
                             int depth,
                             priority_queue<Neighbor>& pq,
                             size_t k)
  {
    if (node == nullptr)
      return;

    int axis = depth % target.length();
    int dist = this->distance(node->point, target);

    pq.push(Neighbor(node->point, node->label, dist));

    if (pq.size() > k) {
      pq.pop(); // Keep only the K nearest neighbors
    }

    // Recursively search the side of the splitting plane that the target is on
    if (target[axis] < node->point[axis]) {
      nearestNeighborSearch(node->left, target, depth + 1, pq, k);
    } else {
      nearestNeighborSearch(node->right, target, depth + 1, pq, k);
    }

    // Check the other side of the splitting plane if necessary
    if (abs(target[axis] - node->point[axis]) < pq.top().distance ||
        pq.size() < k) {
      if (target[axis] < node->point[axis]) {
        nearestNeighborSearch(node->right, target, depth + 1, pq, k);
      } else {
        nearestNeighborSearch(node->left, target, depth + 1, pq, k);
      }
    }
  }

  void set_distance(string distance_name)
  {
    if (distance_name == "ncd") {
      this->distance_fun = ncd;
    } else if (distance_name == "cdm") {
      this->distance_fun = cdm;
    } else {
      this->distance_fun = clm;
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

    // int d = this->floatToIntHash(distance);

    //    std::cout << "computed distance -> d = " << d << " a=>" << distance
    //              << std::endl;
    // std::cout.flush();
    return distance;
  }

public:
  KDTree(std::string distance_name,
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
    std::vector<std::string> compressed(data.size());
    transform(std::execution::par,
              data.begin(),
              data.end(),
              compressed.begin(),
              this->compression_fun);

    root = buildKDTree(compressed, labels, 0, 0, data.size() - 1);
  }

  vector<int> search(const string& query, int k)
  {
    auto target = this->compression_fun(query);
    priority_queue<Neighbor> pq;
    nearestNeighborSearch(root, target, 0, pq, k);
    vector<int> result;
    while (!pq.empty()) {
      result.push_back(pq.top().point.label);
      pq.pop();
    }

    reverse(result.begin(), result.end());
    return result;
  }
};

};

#endif

// int main() {
//     vector<string> points = { "hello", "world", "apple", "banana", "orange",
//     "pear" }; KDTree kdTree(points);
//
//     string target = "appel"; // Misspelled "apple"
//     string nearest = kdTree.findNearestNeighbor(target);
//     cout << "Nearest neighbor to \"" << target << "\" is \"" << nearest <<
//     "\"" << endl;
//
//     return 0;
// }