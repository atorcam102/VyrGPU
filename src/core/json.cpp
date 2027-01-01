#include "core/json.h"

#include <windows.h>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace vyr {

double Json::nonnegative(const std::string& key) const {
  const double n = (*this)[key].num(-1);
  if (!std::isfinite(n) || n < 0) throw std::runtime_error("json: expected nonnegative number for " + key);
  return n;
}

uint64_t Json::count(const std::string& key, uint64_t limit) const {
  const double n = nonnegative(key);
  if (n >= 0x1p53 || n > double(limit) || n != std::floor(n))
    throw std::runtime_error("json: invalid integer for " + key);
  return static_cast<uint64_t>(n);
}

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
      else if (std::isfinite(n_)) {
        // Avoid losing precision when a measured rate is loaded again.
        const auto result = std::to_chars(b, b + sizeof(b), n_);
        if (result.ec != std::errc{}) throw std::runtime_error("json: cannot encode number");
        out.append(b, result.ptr);
        break;
      } else std::snprintf(b, sizeof(b), "null");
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

  [[noreturn]] void err(const char* m) const {
    throw std::runtime_error("json: " + std::string(m) + " at byte " + std::to_string(p));
  }

  char peek() const { return p < t.size() ? t[p] : '\0'; }
  bool take(char c) {
    if (p == t.size() || t[p] != c) return false;
    ++p;
    return true;
  }
  void ws() {
    while (take(' ') || take('\n') || take('\r') || take('\t')) {}
  }

  Json value(int depth = 0) {
    if (depth > 128) err("too many nested values");
    ws();
    if (p == t.size()) err("unexpected end");
    if (take('{')) {
      Json o = Json::object();
      ws();
      if (take('}')) return o;
      for (;;) {
        ws();
        std::string key = string();
        if (o.has(key)) err("duplicate key");
        ws();
        if (!take(':')) err("expected :");
        o[key] = value(depth + 1);
        ws();
        if (take('}')) return o;
        if (!take(',')) err("expected , or }");
      }
    }
    if (take('[')) {
      Json a = Json::array();
      ws();
      if (take(']')) return a;
      for (;;) {
        a.push(value(depth + 1));
        ws();
        if (take(']')) return a;
        if (!take(',')) err("expected , or ]");
      }
    }
    if (peek() == '"') return Json(string());
    if (t.compare(p, 4, "true") == 0) { p += 4; return Json(true); }
    if (t.compare(p, 5, "false") == 0) { p += 5; return Json(false); }
    if (t.compare(p, 4, "null") == 0) { p += 4; return Json(); }
    return number();
  }

  void digits() {
    const size_t start = p;
    while (peek() >= '0' && peek() <= '9') ++p;
    if (p == start) err("expected digit");
  }

  Json number() {
    const char* first = t.data() + p;
    take('-');
    if (!take('0')) digits();
    if (take('.')) digits();
    if (take('e') || take('E')) {
      if (!take('+')) take('-');
      digits();
    }
    double v;
    const auto result = std::from_chars(first, t.data() + p, v);
    if (result.ec != std::errc{} || result.ptr != t.data() + p || !std::isfinite(v)) err("invalid number");
    return Json(v);
  }

  unsigned hex4() {
    if (t.size() - p < 4) err("short Unicode escape");
    unsigned v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = t[p++];
      v *= 16;
      if (c >= '0' && c <= '9') v += c - '0';
      else if (c >= 'a' && c <= 'f') v += c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v += c - 'A' + 10;
      else err("invalid Unicode escape");
    }
    return v;
  }

  void unicode(std::string& s) {
    unsigned cp = hex4();
    if (cp >= 0xD800 && cp <= 0xDBFF) {
      if (!take('\\') || !take('u')) err("missing low surrogate");
      unsigned low = hex4();
      if (low < 0xDC00 || low > 0xDFFF) err("invalid low surrogate");
      cp = 0x10000 + ((cp - 0xD800) << 10) + low - 0xDC00;
    } else if (cp >= 0xDC00 && cp <= 0xDFFF) err("unpaired low surrogate");
    if (cp < 0x80) {
      s += char(cp);
      return;
    }
    const int tail = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
    const unsigned lead = tail == 1 ? 0xC0 : tail == 2 ? 0xE0 : 0xF0;
    s += char(lead | (cp >> (tail * 6)));
    for (int i = tail - 1; i >= 0; --i) s += char(0x80 | ((cp >> (i * 6)) & 0x3F));
  }

  std::string string() {
    if (!take('"')) err("expected string");
    std::string s;
    while (!take('"')) {
      if (p == t.size()) err("unterminated string");
      if (static_cast<unsigned char>(peek()) < 0x20) err("unescaped control character");
      if (!take('\\')) {
        s += t[p++];
        continue;
      }
      if (p == t.size()) err("unfinished escape");
      const char e = t[p++];
      switch (e) {
        case '\\': case '"': case '/': s += e; break;
        case 'n': s += '\n'; break;
        case 'r': s += '\r'; break;
        case 't': s += '\t'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'u': unicode(s); break;
        default: err("invalid escape");
      }
    }
    return s;
  }
};
}  // namespace

Json Json::parse(const std::string& text) {
  Parser ps{text};
  if (text.starts_with("\xEF\xBB\xBF")) ps.p = 3;  // Optional UTF-8 BOM from Windows tools.
  Json result = ps.value();
  ps.ws();
  if (ps.p != text.size()) ps.err("trailing data");
  return result;
}

Json Json::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::string text;
  char block[8192];
  do {
    f.read(block, sizeof(block));
    text.append(block, static_cast<size_t>(f.gcount()));
  } while (f);
  if (f.bad() || !f.eof()) throw std::runtime_error("cannot read " + path);
  try {
    return parse(text);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
}

void require_separate_output(const std::string& output, const std::string& input) {
  namespace fs = std::filesystem;
  const auto dst = fs::weakly_canonical(fs::absolute(output));
  const auto src = fs::weakly_canonical(fs::absolute(input));
  if (CompareStringOrdinal(dst.c_str(), -1, src.c_str(), -1, TRUE) == CSTR_EQUAL ||
      (fs::exists(dst) && fs::exists(src) && fs::equivalent(dst, src)))
    throw std::runtime_error("Output would overwrite input report " + input);
}

bool Json::save(const std::string& destination) const {
  const auto dst = std::filesystem::absolute(destination);
  // Stage in the destination directory. A short write or a failed close
  // must leave the previous measurements available to the next reader.
  struct Temporary {
    wchar_t name[MAX_PATH]{};
    ~Temporary() { if (*name) DeleteFileW(name); }
  } temp;
  if (!GetTempFileNameW(dst.parent_path().c_str(), L"vyr", 0, temp.name)) {
    *temp.name = 0;
    return false;
  }
  if (!write_temporary(temp.name)) return false;
  const bool saved = MoveFileExW(temp.name, dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
  if (saved) *temp.name = 0;
  return saved;
}

bool Json::write_temporary(const std::filesystem::path& path) const {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << dump(2) << "\n";
  f.close();
  return bool(f);
}

}  // namespace vyr
