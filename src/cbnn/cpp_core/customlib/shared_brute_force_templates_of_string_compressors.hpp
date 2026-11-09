#ifndef SHARED_STRING_COMPRESSORS_SHARED_TEMPLATES_HPP
#define SHARED_STRING_COMPRESSORS_SHARED_TEMPLATES_HPP

#pragma once

#include <algorithm>
#include <execution>
#include <functional>
#include <omp.h>
#include <string>
#include <vector>

namespace shared_templates {

inline std::vector<float>
generic_compute_distances(
  const std::string& test_string,
  std::vector<std::string>& training_strings,
  std::function<double(double, double, double)> distance_fun,
  std::function<std::string(std::string, std::string)> cat_fun,
  std::function<std::string(std::string)> compress_fun,
  int threads)
{
  // Compress the test string first
  std::string compressed_test = compress_fun(test_string);
  
  auto transformation_fun =
    [&compressed_test, &distance_fun, &cat_fun, &test_string](std::string d) -> float {
    std::string joined = cat_fun(compressed_test, d);
    float len_test = (float)compressed_test.size();
    float len_d = (float)d.size();
    float len_joined = (float)joined.size();
    float distance = distance_fun(len_test, len_d, len_joined);
    return distance;
  };
  std::vector<float> out(training_strings.size());
  if (threads > 0) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#pragma omp parallel for num_threads(threads)
    for (size_t i = 0; i < training_strings.size(); ++i) {
      out[i] = transformation_fun(training_strings[i]);
    }
  } else {
    std::transform(
      // std::execution::par_unseq,
      training_strings.begin(),
      training_strings.end(),
      out.begin(),
      transformation_fun);
  }
  return out;
}

inline std::vector<std::string>
generic_compress_list_of_strings(
  std::vector<std::string>& strings,
  std::function<std::string(std::string)> compression_fun,
  int threads)
{
  std::vector<std::string> out(strings.size());
  if (threads > 0) {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
#pragma omp parallel for num_threads(threads)
    for (size_t i = 0; i < strings.size(); ++i) {
      out[i] = compression_fun(strings[i]);
    }
  } else {
    std::transform(
      strings.begin(), strings.end(), out.begin(), compression_fun);
  }
  return out;
}

};

#endif