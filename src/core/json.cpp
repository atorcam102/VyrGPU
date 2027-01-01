#include "core/json.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vyr {

Json& Json::operator[](const std::string& k) {
  if (type_ == Type::Null) type_ = Type::Object;
  auto it = o_.find(k);
  if (it != o_.end()) return o_order_[it->second].second;
  o_[k] = o_order_.size();
  o_order_.emplace_back(k, Json());
  return o_order_.back().second;
}

const Json& Json::operator[](const std::string& k) const {
  static const Json null_value;
  auto it = o_.find(k);
  return it == o_.end() ? null_value : o_order_[it->second].second;
}

void Json::push(Json v) {
  if (type_ == Type::Null) type_ = Type::Array;
  a_.push_back(std::move(v));
}

static void escape(std::string& out, const std::string& s) {
  out += '"';
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          out += b;
        } else out += c;
    }
  }
  out += '"';
}

void Json::dump_to(std::string& out, int indent, int depth) const {
  auto nl = [&](int d) {
    if (indent <= 0) return;
    out += '\n';
    out.append(size_t(d * indent), ' ');
  };
  switch (type_) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += b_ ? "true" : "false"; break;
    case Type::Number: {
      char b[64];
      if (std::isfinite(n_) && std::floor(n_) == n_ && std::fabs(n_) < 1e15) std::snprintf(b, sizeof(b), "%.0f", n_);
      else if (std::isfinite(n_)) std::snprintf(b, sizeof(b), "%.6g", n_);
      else std::snprintf(b, sizeof(b), "null");
      out += b;
      break;
    }
    case Type::String: escape(out, s_); break;
    case Type::Array:
      out += '[';
      for (size_t i = 0; i < a_.size(); ++i) {
        if (i) out += ',';
        nl(depth + 1);
        a_[i].dump_to(out, indent, depth + 1);
      }
      if (!a_.empty()) nl(depth);
      out += ']';
      break;
    case Type::Object:
      out += '{';
      for (size_t i = 0; i < o_order_.size(); ++i) {
        if (i) out += ',';
        nl(depth + 1);
        escape(out, o_order_[i].first);
        out += indent > 0 ? ": " : ":";
        o_order_[i].second.dump_to(out, indent, depth + 1);
      }
      if (!o_order_.empty()) nl(depth);
      out += '}';
      break;
  }
}

std::string Json::dump(int indent) const {
  std::string s;
  dump_to(s, indent, 0);
  return s;
}

namespace {
struct Parser {
  const std::string& t;
  size_t p = 0;
  void ws() { while (p < t.size() && std::isspace(static_cast<unsigned char>(t[p]))) ++p; }
  [[noreturn]] void err(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
  Json value() {
    ws();
    if (p >= t.size()) err("eof");
    char c = t[p];
    if (c == '{') {
      ++p;
      Json o = Json::object();
      ws();
      if (t[p] == '}') { ++p; return o; }
      for (;;) {
        ws();
        std::string k = string();
        ws();
        if (t[p++] != ':') err("expected :");
        o[k] = value();
        ws();
        if (t[p] == ',') { ++p; continue; }
        if (t[p] == '}') { ++p; return o; }
        err("expected , or }");
      }
    }
    if (c == '[') {
      ++p;
      Json a = Json::array();
      ws();
      if (t[p] == ']') { ++p; return a; }
      for (;;) {
        a.push(value());
        ws();
        if (t[p] == ',') { ++p; continue; }
        if (t[p] == ']') { ++p; return a; }
        err("expected , or ]");
      }
    }
    if (c == '"') return Json(string());
    if (t.compare(p, 4, "true") == 0) { p += 4; return Json(true); }
    if (t.compare(p, 5, "false") == 0) { p += 5; return Json(false); }
    if (t.compare(p, 4, "null") == 0) { p += 4; return Json(); }
    size_t end;
    double d = std::stod(t.substr(p), &end);
    p += end;
    return Json(d);
  }
  std::string string() {
    if (t[p] != '"') err("expected string");
    ++p;
    std::string s;
    while (p < t.size() && t[p] != '"') {
      if (t[p] == '\\') {
        ++p;
        char e = t[p++];
        if (e == 'n') s += '\n';
        else if (e == 't') s += '\t';
        else if (e == 'r') s += '\r';
        else if (e == 'u') { s += '?'; p += 4; }
        else s += e;
      } else s += t[p++];
    }
    ++p;
    return s;
  }
};
}  // namespace

Json Json::parse(const std::string& text) {
  Parser ps{text};
  return ps.value();
}

Json Json::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str());
}

bool Json::save(const std::string& path) const {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << dump(2) << "\n";
  f.close();
  return bool(f);
}

}  // namespace vyr
