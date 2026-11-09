#ifndef DISTANCES_HPP
#define DISTANCES_HPP

#pragma once

namespace compressed_distances {

inline double
ncd(double compressed_value_a,
    double compressed_value_b,
    double compressed_value_ab)
{
  double denominator = std::max(compressed_value_a, compressed_value_b);
  double minima = std::min(compressed_value_a, compressed_value_b);
  double numerator = compressed_value_ab - minima;
  double distance = numerator / denominator;
  return distance;
}

inline double
cdm(double compressed_value_a,
    double compressed_value_b,
    double compressed_value_ab)
{
  double denominator = compressed_value_a + compressed_value_b;
  double numerator = compressed_value_ab;
  double distance = numerator / denominator;
  return distance;
}

inline double
clm(double compressed_value_a,
    double compressed_value_b,
    double compressed_value_ab)
{
  double denominator = compressed_value_ab;
  double sum = compressed_value_a + compressed_value_b - compressed_value_ab;
  double distance = 1.0 - sum / denominator;
  return distance;
}

inline std::function<double(double, double, double)>
get_distance_function_by_name(std::string distance_name)
{
  if (distance_name == "ncd") {
    return ncd;
  } else if (distance_name == "cdm") {
    return cdm;
  } else {
    return clm;
  }
}

};
#endif