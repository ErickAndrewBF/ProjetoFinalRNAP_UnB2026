#include <algorithm>
#include <cstdint>
#include <cstring>
#include <execution>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "compression_operations/zstd_operations.hpp"
#include "customlib/shared_brute_force_templates_of_string_compressors.hpp"
#include "customlib/shared_compressed_distances.hpp"

using namespace compressed_distances;
using namespace shared_templates;
using namespace zstd_compression_operations;

/* Interfacing functions */
std::vector<std::string>
c_zstd_compress_list_of_strings(std::vector<std::string>& strings, int threads)
{
  return generic_compress_list_of_strings(
    strings, c_zstd_string_compress, threads);
}

std::vector<float>
c_zstd_compute_distances_ncd(const std::string& test_string,
                             std::vector<std::string>& training_strings,
                             int threads)
{
  return generic_compute_distances(
    test_string, training_strings, ncd, c_zstd_cat, c_zstd_string_compress, threads);
}

std::vector<float>
c_zstd_compute_distances_clm(const std::string& test_string,
                             std::vector<std::string>& training_strings,
                             int threads)
{
  return generic_compute_distances(
    test_string, training_strings, clm, c_zstd_cat, c_zstd_string_compress, threads);
}

std::vector<float>
c_zstd_compute_distances_cdm(const std::string& test_string,
                             std::vector<std::string>& training_strings,
                             int threads)
{
  return generic_compute_distances(
    test_string, training_strings, cdm, c_zstd_cat, c_zstd_string_compress, threads);
}

/* END of interfacing functions */