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

#include "compression_operations/fse_operations.hpp"
#include "customlib/shared_brute_force_templates_of_string_compressors.hpp"
#include "customlib/shared_compressed_distances.hpp"

using namespace compressed_distances;
using namespace shared_templates;
using namespace fse_compression_operations;

/* Interfacing functions */
std::vector<std::string>
c_fse_compress_list_of_strings(std::vector<std::string>& strings, int threads)
{
  return generic_compress_list_of_strings(
    strings, c_fse_string_compress, threads);
}

std::vector<float>
c_fse_compute_distances_ncd(const std::string& test_string,
                              std::vector<std::string>& training_strings,
                              int threads)
{
  return generic_compute_distances(
    test_string, training_strings, ncd, c_fse_cat, c_fse_string_compress, threads);
}

std::vector<float>
c_fse_compute_distances_clm(const std::string& test_string,
                              std::vector<std::string>& training_strings,
                              int threads)
{
  return generic_compute_distances(
    test_string, training_strings, clm, c_fse_cat, c_fse_string_compress, threads);
}

std::vector<float>
c_fse_compute_distances_cdm(const std::string& test_string,
                              std::vector<std::string>& training_strings,
                              int threads)
{
  return generic_compute_distances(
    test_string, training_strings, cdm, c_fse_cat, c_fse_string_compress, threads);
}

/* END of interfacing functions */
