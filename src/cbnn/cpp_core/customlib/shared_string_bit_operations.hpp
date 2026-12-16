#ifndef SHARED_STRING_BIT_OPERATIONS_HPP
#define SHARED_STRING_BIT_OPERATIONS_HPP

#pragma once

#include <bit>
#include <sstream>
#include <cstdint>

namespace bit_string_operations {

// TODO: In c++23 it would be easily replaced by std::byteswap
inline uint16_t
read_uint16_from_2bytes(char buffer[2])
{
  uint8_t first_byte = static_cast<uint8_t>(buffer[1]);
  uint8_t second_byte = static_cast<uint8_t>(buffer[0]);
  uint16_t concatenated_bytes = (first_byte << 8) | second_byte;
  return concatenated_bytes;
}

inline uint16_t
read_uint16_from_istringstream(std::istringstream& iss)
{
  char buffer[2];
  iss.read(buffer, 2);
  uint16_t buffer_size = read_uint16_from_2bytes(buffer);
  return buffer_size;
}

inline std::string
read_string_from_istringstream(std::istringstream& iss,
                               std::size_t number_of_bytes)
{
  std::string out;
  char ch;
  for (std::size_t i = 0; i < number_of_bytes; i++) {
    iss.get(ch);
    out += ch;
  }
  return out;
}

inline std::ostringstream&
write_uint16_to_ostringstream(uint16_t two_bytes, std::ostringstream& oss)
{
  oss.write(reinterpret_cast<const char*>(&two_bytes), sizeof(two_bytes));
  return oss;
}

inline std::ostringstream&
write_cstring_to_ostringstream(const char* str,
                               std::size_t number_of_chars,
                               std::ostringstream& oss)
{
  for (std::size_t c = 0; c < number_of_chars; c++)
    oss << str[c];
  return oss;
}

};

#endif