// A file name in the system temp directory, with forward slashes so it can
// also sit inside a JSON string on Windows.
#pragma once
#include <filesystem>
#include <string>

inline std::string test_temp_file(std::string const& name) {
  return (std::filesystem::temp_directory_path() / name).generic_string();
}
