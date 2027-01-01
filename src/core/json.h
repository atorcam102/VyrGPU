// Minimal JSON value used for benchmark results and topology profiles.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vyr {

// Protect input measurements even when an output uses a path alias.
void require_separate_output(const std::string& output, const std::string& input);

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Json() = default;
  Json(std::nullptr_t) {}
  Json(bool b) : type_(Type::Bool), b_(b) {}
  Json(double d) : type_(Type::Number), n_(d) {}
  Json(int v) : type_(Type::Number), n_(v) {}
  Json(unsigned v) : type_(Type::Number), n_(v) {}
  Json(long long v) : type_(Type::Number), n_(double(v)) {}
  Json(unsigned long long v) : type_(Type::Number), n_(double(v)) {}
  Json(long v) : type_(Type::Number), n_(double(v)) {}
  Json(unsigned long v) : type_(Type::Number), n_(double(v)) {}
  Json(const char* s) : type_(Type::String), s_(s) {}
  Json(std::string s) : type_(Type::String), s_(std::move(s)) {}

  static Json array() { Json j; j.type_ = Type::Array; return j; }
  static Json object() { Json j; j.type_ = Type::Object; return j; }

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  double num(double def = 0) const { return type_ == Type::Number ? n_ : def; }
  // Required measurement fields must not silently default to zero.
  double nonnegative(const std::string& key) const;
  uint64_t count(const std::string& key, uint64_t limit = (1ULL << 53) - 1) const;
  bool boolean(bool def = false) const { return type_ == Type::Bool ? b_ : def; }
  const std::string& str() const { return s_; }

  Json& operator[](const std::string& k);
  const Json& operator[](const std::string& k) const;
  Json& operator[](size_t i) { return a_.at(i); }
  const Json& operator[](size_t i) const { return a_.at(i); }
  bool has(const std::string& k) const { return o_.count(k) != 0; }
  void push(Json v);
  size_t size() const { return type_ == Type::Array ? a_.size() : o_.size(); }
  const std::vector<Json>& items() const { return a_; }
  const std::vector<std::pair<std::string, Json>>& fields() const { return o_order_; }

  std::string dump(int indent = 2) const;
  static Json parse(const std::string& text);
  static Json load(const std::string& path);
  bool save(const std::string& path) const;

 private:
  bool write_temporary(const std::filesystem::path& path) const;
  void dump_to(std::string& out, int indent, int depth) const;
  Type type_ = Type::Null;
  bool b_ = false;
  double n_ = 0;
  std::string s_;
  std::vector<Json> a_;
  std::map<std::string, size_t> o_;
  std::vector<std::pair<std::string, Json>> o_order_;
};

}  // namespace vyr
