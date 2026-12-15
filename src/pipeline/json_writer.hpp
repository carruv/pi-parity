// Minimal JSON writer for the run, progress and benchmark files: objects, strings, integers, doubles, booleans.
// One key per line, two spaces of indentation per level. Doubles are written with 6 significant digits.
#pragma once
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../core/int_math.hpp"

class JsonWriter {
 public:
  JsonWriter& object(const char* k) {
    key(k);
    text_ += "{";
    first_.push_back(true);
    return *this;
  }
  JsonWriter& end() {
    first_.pop_back();
    text_ += "\n";
    text_.append(2 * first_.size(), ' ');
    text_ += "}";
    return *this;
  }
  JsonWriter& integer(const char* k, pp::u64 v) {
    key(k);
    text_ += std::to_string((unsigned long long)v);
    return *this;
  }
  JsonWriter& number(const char* k, double v) {
    key(k);
    char buffer[64];
    if (std::isfinite(v))
      snprintf(buffer, sizeof buffer, "%.6g", v);
    else
      snprintf(buffer, sizeof buffer, "null");
    text_ += buffer;
    return *this;
  }
  JsonWriter& string(const char* k, const std::string& v) {
    key(k);
    text_ += "\"";
    for (char c : v) {
      if (c == '"' || c == '\\') text_ += '\\';
      if ((unsigned char)c >= 32) text_ += c;  // control characters are dropped
    }
    text_ += "\"";
    return *this;
  }
  JsonWriter& boolean(const char* k, bool v) {
    key(k);
    text_ += v ? "true" : "false";
    return *this;
  }
  std::string finish() {
    while (first_.size() > 1) end();
    text_ += "\n}\n";
    return text_;
  }

 private:
  void key(const char* k) {
    if (!first_.back()) text_ += ",";
    first_.back() = false;
    text_ += "\n";
    text_.append(2 * first_.size(), ' ');
    text_ += "\"";
    text_ += k;
    text_ += "\": ";
  }
  std::string text_ = "{";
  std::vector<bool> first_{true};  // per open object: no key written yet
};
