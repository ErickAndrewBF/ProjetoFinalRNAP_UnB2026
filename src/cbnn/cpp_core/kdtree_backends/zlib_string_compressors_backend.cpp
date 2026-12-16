#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

#pragma once

#include "compression_operations/zlib_operations.hpp"
#include "customlib/shared_kdtree_templates_of_string_compressors_backend.hpp"

using namespace std;
using namespace shared_kdtree_templates;
using namespace zlib_compression_operations;

class ZLibKDTree
{
private:
  KDTree kdtree;
  int k;

public:
  ZLibKDTree(string distance_name, int k_)
    : kdtree(distance_name, c_zlib_string_compress, c_zlib_cat)
    , k(k_)
  {
  }

  void fit(std::vector<std::string>& data, std::vector<int>& labels)
  {
    kdtree.create(data, labels);
  }

  vector<int> predict(std::string data) { return kdtree.search(data, this->k); }

  ~ZLibKDTree() {}
};