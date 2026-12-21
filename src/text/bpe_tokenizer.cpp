#include "text/bpe_tokenizer.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace qwedit::text {
namespace {

// GPT-2 ByteLevel reversible byte <-> UTF-8 Unicode char table.
struct ByteLevelTables {
  std::array<std::string, 256> byte_to_u8;
  std::unordered_map<std::string, std::uint8_t> u8_to_byte;

  ByteLevelTables() {
    auto cp_to_utf8 = [](int cp) -> std::string {
      std::string s;
      if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
      } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
      return s;
    };

    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
      int cp = direct[b] ? b : (256 + extra++);
      std::string u8 = cp_to_utf8(cp);
      byte_to_u8[b] = u8;
      u8_to_byte[u8] = static_cast<std::uint8_t>(b);
    }
  }
};

const ByteLevelTables& byte_tables() {
  static const ByteLevelTables t;
  return t;
}

struct Cp {
  std::int32_t code = 0;
  std::size_t off = 0;
  std::size_t len = 0;
};

Cp next_cp(std::string_view s, std::size_t pos) {
  utf8proc_int32_t cp = 0;
  const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(s.data() + pos),
                                  static_cast<utf8proc_ssize_t>(s.size() - pos), &cp);
  if (n <= 0) return {static_cast<unsigned char>(s[pos]), pos, 1};
  return {cp, pos, static_cast<std::size_t>(n)};
}

bool is_letter(std::int32_t cp) {
  const auto cat = utf8proc_category(cp);
  return cat >= UTF8PROC_CATEGORY_LU && cat <= UTF8PROC_CATEGORY_LO;
}

bool is_number(std::int32_t cp) {
  const auto cat = utf8proc_category(cp);
  return cat >= UTF8PROC_CATEGORY_ND && cat <= UTF8PROC_CATEGORY_NO;
}

bool is_space(std::int32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
  const auto cat = utf8proc_category(cp);
  return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL || cat == UTF8PROC_CATEGORY_ZP;
}

bool is_newline(std::int32_t cp) { return cp == '\n' || cp == '\r'; }

// Exact matcher for Qwen2/Qwen3/Qwen3.5 regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   |[^\r\n\p{L}\p{N}]?\p{L}+
//   |\p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
std::size_t match_qwen_piece(std::string_view s, std::size_t start) {
  const std::size_t N = s.size();
  // 1. Contractions
  if (s[start] == '\'' && start + 1 < N) {
    auto lo = [](char c) -> char { return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c; };
    const char c1 = lo(s[start + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return start + 2;
    if (start + 2 < N) {
      const char c2 = lo(s[start + 2]);
      if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
        return start + 3;
      }
    }
  }

  const Cp first = next_cp(s, start);

  // 2. [^\r\n\p{L}\p{N}]?\p{L}+
  if (is_letter(first.code)) {
    std::size_t p = start + first.len;
    while (p < N) {
      const Cp c = next_cp(s, p);
      if (!is_letter(c.code)) break;
      p += c.len;
    }
    return p;
  }
  if (!is_newline(first.code) && !is_number(first.code) && start + first.len < N) {
    const Cp second = next_cp(s, start + first.len);
    if (is_letter(second.code)) {
      std::size_t p = start + first.len + second.len;
      while (p < N) {
        const Cp c = next_cp(s, p);
        if (!is_letter(c.code)) break;
        p += c.len;
      }
      return p;
    }
  }

  // 3. \p{N}
  if (is_number(first.code)) return start + first.len;

  // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
  auto is_punct = [](std::int32_t cp) {
    return !is_space(cp) && !is_letter(cp) && !is_number(cp);
  };
  {
    std::size_t p = start;
    if (first.code == ' ' && start + first.len < N) {
      const Cp second = next_cp(s, start + first.len);
      if (is_punct(second.code)) p = start + first.len;
    }
    if (p < N) {
      const Cp cur = next_cp(s, p);
      if (is_punct(cur.code)) {
        p += cur.len;
        while (p < N) {
          const Cp c = next_cp(s, p);
          if (!is_punct(c.code)) break;
          p += c.len;
        }
        while (p < N && (s[p] == '\r' || s[p] == '\n')) ++p;
        return p;
      }
    }
  }

  // 5 & 6 & 7. \s*[\r\n]+ | \s+(?!\S) | \s+
  if (is_space(first.code)) {
    std::size_t p = start;
    std::size_t last_nl_end = 0;
    while (p < N) {
      const Cp c = next_cp(s, p);
      if (!is_space(c.code)) break;
      p += c.len;
      if (is_newline(c.code)) last_nl_end = p;
    }
    if (last_nl_end > start) return last_nl_end;
    if (p < N && p - start > first.len) {
      std::size_t prev = start;
      std::size_t q = start;
      while (q < p) {
        prev = q;
        q += next_cp(s, q).len;
      }
      if (prev > start) return prev;
    }
    return p;
  }

  return start + first.len;
}

std::string nfc_normalize(std::string_view s) {
  utf8proc_uint8_t* out = nullptr;
  const auto len = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(s.data()),
                                static_cast<utf8proc_ssize_t>(s.size()), &out,
                                static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  if (len < 0 || !out) return std::string(s);
  std::string res(reinterpret_cast<const char*>(out), static_cast<std::size_t>(len));
  std::free(out);
  return res;
}

}  // namespace

BpeTokenizer BpeTokenizer::load(const std::filesystem::path& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("BpeTokenizer: cannot open " + path.string());
  nlohmann::json j;
  ifs >> j;

  BpeTokenizer tok;
  if (j.contains("normalizer") && j["normalizer"].is_object()) {
    tok.use_nfc_ = (j["normalizer"].value("type", "") == "NFC");
  }

  const auto& model = j.at("model");
  const auto& vocab = model.at("vocab");
  std::int32_t max_id = -1;
  tok.token_to_id_.reserve(vocab.size() + 64);
  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    const std::int32_t id = it.value().get<std::int32_t>();
    tok.token_to_id_.emplace(it.key(), id);
    if (id > max_id) max_id = id;
  }

  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (const auto& a : j["added_tokens"]) {
      const std::int32_t id = a.at("id").get<std::int32_t>();
      const std::string content = a.at("content").get<std::string>();
      tok.special_to_id_[content] = id;
      tok.max_special_len_ = std::max(tok.max_special_len_, content.size());
      if (id > max_id) max_id = id;
    }
  }

  tok.id_to_token_.resize(static_cast<std::size_t>(max_id + 1));
  for (const auto& [k, id] : tok.token_to_id_) {
    tok.id_to_token_[static_cast<std::size_t>(id)] = k;
  }
  for (const auto& [k, id] : tok.special_to_id_) {
    tok.id_to_token_[static_cast<std::size_t>(id)] = k;
  }

  const auto& merges = model.at("merges");
  tok.merge_ranks_.reserve(merges.size() * 2);
  std::int32_t rank = 0;
  for (const auto& m : merges) {
    std::string key;
    if (m.is_array() && m.size() == 2) {
      key = m[0].get<std::string>() + '\x01' + m[1].get<std::string>();
    } else if (m.is_string()) {
      const auto s = m.get<std::string>();
      const auto sp = s.find(' ');
      if (sp == std::string::npos) continue;
      key = s.substr(0, sp) + '\x01' + s.substr(sp + 1);
    } else {
      continue;
    }
    tok.merge_ranks_.emplace(std::move(key), rank++);
  }

  return tok;
}

void BpeTokenizer::encode_piece(std::string_view utf8_piece, std::vector<std::int32_t>& out) const {
  if (utf8_piece.empty()) return;
  const auto& tbl = byte_tables();

  std::vector<std::string> symbols;
  symbols.reserve(utf8_piece.size());
  for (unsigned char b : utf8_piece) {
    symbols.push_back(tbl.byte_to_u8[b]);
  }

  // Fast path: whole piece already in vocab
  if (symbols.size() > 1) {
    std::string whole;
    whole.reserve(utf8_piece.size() * 2);
    for (const auto& sym : symbols) whole += sym;
    auto it = token_to_id_.find(whole);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
      return;
    }
  }

  while (symbols.size() > 1) {
    std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
    std::size_t best_idx = symbols.size();
    std::string probe;
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      probe.clear();
      probe.append(symbols[i]);
      probe.push_back('\x01');
      probe.append(symbols[i + 1]);
      auto it = merge_ranks_.find(probe);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == symbols.size()) break;

    const std::string a = symbols[best_idx];
    const std::string b = symbols[best_idx + 1];
    std::vector<std::string> next;
    next.reserve(symbols.size());
    for (std::size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] == a && symbols[i + 1] == b) {
        next.push_back(a + b);
        i += 2;
      } else {
        next.push_back(std::move(symbols[i]));
        ++i;
      }
    }
    symbols = std::move(next);
  }

  for (const auto& sym : symbols) {
    auto it = token_to_id_.find(sym);
    if (it == token_to_id_.end()) {
      throw std::runtime_error("BpeTokenizer: unknown symbol `" + sym + "`");
    }
    out.push_back(it->second);
  }
}

std::vector<std::int32_t> BpeTokenizer::encode(std::string_view text, bool allow_special) const {
  std::string normalized;
  std::string_view sv = text;
  if (use_nfc_) {
    normalized = nfc_normalize(text);
    sv = normalized;
  }

  std::vector<std::int32_t> out;
  out.reserve(sv.size() / 3 + 8);

  auto encode_chunk = [&](std::string_view chunk) {
    std::size_t pos = 0;
    while (pos < chunk.size()) {
      const std::size_t end = match_qwen_piece(chunk, pos);
      encode_piece(chunk.substr(pos, end - pos), out);
      pos = end;
    }
  };

  if (!allow_special || special_to_id_.empty()) {
    encode_chunk(sv);
    return out;
  }

  std::size_t seg_start = 0;
  std::size_t pos = 0;
  while (pos < sv.size()) {
    std::int32_t matched_id = -1;
    std::size_t matched_len = 0;
    if (sv[pos] == '<') {
      const std::size_t max_l = std::min(max_special_len_, sv.size() - pos);
      for (std::size_t l = max_l; l >= 2; --l) {
        auto it = special_to_id_.find(std::string(sv.substr(pos, l)));
        if (it != special_to_id_.end()) {
          matched_id = it->second;
          matched_len = l;
          break;
        }
      }
    }
    if (matched_id >= 0) {
      if (pos > seg_start) encode_chunk(sv.substr(seg_start, pos - seg_start));
      out.push_back(matched_id);
      pos += matched_len;
      seg_start = pos;
    } else {
      ++pos;
    }
  }
  if (seg_start < sv.size()) encode_chunk(sv.substr(seg_start));
  return out;
}

std::vector<std::int32_t> BpeTokenizer::encode_moss_prompt(std::string_view prompt,
                                                           std::size_t max_len) const {
  std::string formatted;
  formatted.reserve(prompt.size() + 64);
  formatted.append("<|im_start|>user\n");
  formatted.append(prompt);
  formatted.append("<|im_end|>\n<|im_start|>assistant\n<think>\n");
  auto ids = encode(formatted, /*allow_special=*/true);
  if (ids.size() > max_len) ids.resize(max_len);
  return ids;
}

std::string BpeTokenizer::decode(const std::vector<std::int32_t>& ids) const {
  const auto& tbl = byte_tables();
  std::string out;
  for (std::int32_t id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) continue;
    const std::string& tok = id_to_token_[static_cast<std::size_t>(id)];
    if (special_to_id_.find(tok) != special_to_id_.end()) {
      out += tok;
      continue;
    }
    std::size_t p = 0;
    while (p < tok.size()) {
      const Cp c = next_cp(tok, p);
      std::string sym(tok.data() + p, c.len);
      auto it = tbl.u8_to_byte.find(sym);
      if (it != tbl.u8_to_byte.end()) {
        out.push_back(static_cast<char>(it->second));
      } else {
        out += sym;
      }
      p += c.len;
    }
  }
  return out;
}

}  // namespace qwedit::text
