// Standalone Official-Format `Rime::Grammar/1.0` (.gram) Builder & Octagram Verifier
// Bit-for-bit identical binary layout to lotem/librime-octagram (GramDb + Darts-clone + Octagram::Query).
//
// Usage:
//   hakka_gram_tool build <input_tsv_or_stdin> <output.gram>
//   hakka_gram_tool query <model.gram> <context> <word> [is_rear=0|1]
//   hakka_gram_tool verify <model.gram>   (reads "context\tword\tis_rear\n" from stdin, prints score)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "darts.h"

namespace hakka_gram {

static constexpr int kMaxEncodedUnicode = 8;
static constexpr int kMaxResults = 8;
static constexpr double kValueScale = 10000.0;
static const char* kGrammarFormat = "Rime::Grammar/1.0";

// Exact binary header layout matching `rime::grammar::Metadata` in librime-octagram/src/gram_db.h
// and `rime::OffsetPtr<char, int32_t>` in librime/src/rime/dict/mapped_file.h.
struct Metadata {
  char format[32];
  uint32_t db_checksum;
  uint32_t double_array_size;
  int32_t double_array_offset;  // relative to &double_array_offset
};
static_assert(sizeof(Metadata) == 44, "Metadata must be exactly 44 bytes (matching librime MappedFile)");
static_assert(offsetof(Metadata, double_array_offset) == 40, "OffsetPtr must sit at byte 40");

// Minimal exact UTF-8 forward & backward iterator (replacing utf8cpp dependency)
inline uint32_t utf8_next(const char*& p) {
  unsigned char c0 = static_cast<unsigned char>(*p++);
  if (c0 < 0x80) return c0;
  if ((c0 & 0xE0) == 0xC0) {
    uint32_t c1 = static_cast<unsigned char>(*p++) & 0x3F;
    return ((c0 & 0x1F) << 6) | c1;
  }
  if ((c0 & 0xF0) == 0xE0) {
    uint32_t c1 = static_cast<unsigned char>(*p++) & 0x3F;
    uint32_t c2 = static_cast<unsigned char>(*p++) & 0x3F;
    return ((c0 & 0x0F) << 12) | (c1 << 6) | c2;
  }
  uint32_t c1 = static_cast<unsigned char>(*p++) & 0x3F;
  uint32_t c2 = static_cast<unsigned char>(*p++) & 0x3F;
  uint32_t c3 = static_cast<unsigned char>(*p++) & 0x3F;
  return ((c0 & 0x07) << 18) | (c1 << 12) | (c2 << 6) | c3;
}

inline void utf8_prior(const char*& p) {
  do {
    --p;
  } while ((static_cast<unsigned char>(*p) & 0xC0) == 0x80);
}

inline int utf8_distance(const char* begin, const char* end) {
  int n = 0;
  for (const char* p = begin; p < end; ) {
    utf8_next(p);
    ++n;
  }
  return n;
}

// Exact copy of `rime::grammar::encode` from librime-octagram/src/gram_encoding.cc
std::string gram_encode(const char* begin, const char* end) {
  char encoded_str[kMaxEncodedUnicode * 8];
  char* e = encoded_str;
  int count = 0;
  for (const char* p = begin; p < end && count < kMaxEncodedUnicode; ++count) {
    uint32_t u = utf8_next(p);
    if (u < 0x80) {
      if (u == 0) {
        *e++ = char(0xE0);
      } else {
        *e++ = char(u);
      }
    } else if (u >= 0x4000 && u < 0xA000) {
      if ((u & 0xFF) == 0) {
        *e++ = char(0xE1);
        *e++ = char((u >> 8) + 0x40);
      } else {
        *e++ = char((u >> 8) + 0x40);
        *e++ = char(u & 0xFF);
      }
    } else {
      int bits = 32;
      while (bits > 0 && (u & 0xFE000000u) == 0) {
        bits -= 7;
        u <<= 7;
      }
      int bytes_to_encode = (bits + 6) / 7;
      *e++ = char(0xE0 | bytes_to_encode);
      while (bytes_to_encode > 0) {
        --bytes_to_encode;
        *e++ = char(((u >> 25) & 0x7F) | 0x80);
        u <<= 7;
      }
    }
  }
  return std::string(encoded_str, e);
}

inline std::string gram_encode(const std::string& s) {
  return gram_encode(s.c_str(), s.c_str() + s.length());
}

inline const char* next_unicode(const char* p) {
  return p + ((*p & 0x80) == 0 ? 1 :
              (*p & 0xF0) == 0xE0 ? (*p & 0x0F) + 1 : 2);
}

inline size_t unicode_length(const std::string& encoded, size_t length) {
  const char* begin = encoded.c_str();
  const char* end = begin + length;
  size_t len = 0;
  for (const char* p = begin; p < end; p = next_unicode(p)) {
    ++len;
  }
  return len;
}

// Build official `.gram` file from sorted unique `(encoded_key, weight)` pairs
bool build_gram_file(const std::string& in_path, const std::string& out_path) {
  std::ifstream fin;
  std::istream* inp = &std::cin;
  if (in_path != "-") {
    fin.open(in_path);
    if (!fin) {
      std::cerr << "ERROR: cannot open input " << in_path << "\n";
      return false;
    }
    inp = &fin;
  }

  std::vector<std::pair<std::string, double>> raw;
  raw.reserve(250000);
  std::string key;
  double val = 0.0;
  while (*inp >> key >> val) {
    if (key.empty() || val <= 0.0) continue;
    // Skip keys longer than kMaxEncodedUnicode codepoints
    if (utf8_distance(key.c_str(), key.c_str() + key.length()) > kMaxEncodedUnicode) continue;
    raw.emplace_back(gram_encode(key), val);
  }
  if (raw.empty()) {
    std::cerr << "ERROR: empty grammar input\n";
    return false;
  }

  // Sort & deduplicate (keeping maximum weight on duplicate encoded key)
  std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second > b.second;
  });
  std::vector<std::pair<std::string, double>> data;
  data.reserve(raw.size());
  for (const auto& kv : raw) {
    if (data.empty() || data.back().first != kv.first) {
      data.push_back(kv);
    }
  }

  std::vector<const char*> keys;
  std::vector<size_t> lengths;
  std::vector<int> values;
  keys.reserve(data.size());
  lengths.reserve(data.size());
  values.reserve(data.size());
  for (const auto& kv : data) {
    keys.push_back(kv.first.c_str());
    lengths.push_back(kv.first.size());
    int iv = std::max(0, int(std::log(kv.second) * kValueScale));
    values.push_back(iv);
  }

  Darts::DoubleArray trie;
  if (0 != trie.build(data.size(), keys.data(), lengths.data(), values.data())) {
    std::cerr << "ERROR: Darts::DoubleArray::build failed!\n";
    return false;
  }

  size_t array_size = trie.size();
  size_t image_size = trie.total_size();
  Metadata meta;
  std::memset(&meta, 0, sizeof(meta));
  std::strncpy(meta.format, kGrammarFormat, std::strlen(kGrammarFormat));
  meta.db_checksum = 0;
  meta.double_array_size = static_cast<uint32_t>(array_size);
  // Array immediately follows Metadata (offset 44); relative to &double_array_offset (offset 40) -> +4
  meta.double_array_offset = static_cast<int32_t>(sizeof(Metadata) - offsetof(Metadata, double_array_offset));

  std::ofstream fout(out_path, std::ios::binary);
  if (!fout) {
    std::cerr << "ERROR: cannot open output " << out_path << "\n";
    return false;
  }
  fout.write(reinterpret_cast<const char*>(&meta), sizeof(meta));
  fout.write(reinterpret_cast<const char*>(trie.array()), image_size);
  fout.close();

  std::cout << "BUILT " << out_path << " | entries=" << data.size()
            << " | trie_units=" << array_size
            << " | bytes=" << (sizeof(meta) + image_size) << "\n";
  return true;
}

// Exact official `GramDb::Load` + `Octagram::Query` reader for bit-exact verification!
struct GramReader {
  std::vector<char> buf;
  Darts::DoubleArray trie;
  int collocation_max_length = 4;
  int collocation_min_length = 2;
  double collocation_penalty = -12.0;
  double non_collocation_penalty = -12.0;
  double weak_collocation_penalty = -24.0;
  double rear_penalty = -18.0;

  bool load(const std::string& path) {
    std::ifstream fin(path, std::ios::binary | std::ios::ate);
    if (!fin) return false;
    size_t sz = static_cast<size_t>(fin.tellg());
    if (sz < sizeof(Metadata)) return false;
    buf.resize(sz);
    fin.seekg(0);
    fin.read(buf.data(), sz);
    const Metadata* meta = reinterpret_cast<const Metadata*>(buf.data());
    if (std::strncmp(meta->format, "Rime::Grammar/", 14) != 0) return false;
    const char* arr = reinterpret_cast<const char*>(&meta->double_array_offset) + meta->double_array_offset;
    if (arr < buf.data() || arr + size_t(meta->double_array_size) * 4 > buf.data() + sz) return false;
    trie.set_array(arr, meta->double_array_size);
    return true;
  }

  int lookup(const std::string& ctx_enc, const std::string& word_enc,
             Darts::DoubleArray::result_pair_type results[kMaxResults]) const {
    size_t node_pos = 0;
    size_t key_pos = 0;
    trie.traverse(ctx_enc.c_str(), node_pos, key_pos, ctx_enc.length());
    if (key_pos == ctx_enc.length()) {
      return static_cast<int>(trie.commonPrefixSearch(
          word_enc.c_str(), results, kMaxResults, word_enc.length(), node_pos));
    }
    return 0;
  }

  double query(const std::string& context, const std::string& word, bool is_rear) const {
    if (context.empty()) {
      return non_collocation_penalty;
    }
    double result = non_collocation_penalty;
    Darts::DoubleArray::result_pair_type matches[kMaxResults];
    int n = std::min(kMaxEncodedUnicode, collocation_max_length - 1);

    // last_n_unicode(context, n)
    const char* c_beg = context.c_str();
    const char* c_end = c_beg + context.length();
    const char* c_p = c_end;
    int context_len = 0;
    while (c_p != c_beg && context_len < n) {
      utf8_prior(c_p);
      ++context_len;
    }
    std::string context_query = gram_encode(c_p, c_end);

    // first_n_unicode(word, n)
    const char* w_beg = word.c_str();
    const char* w_end = w_beg + word.length();
    const char* w_p = w_beg;
    int word_query_len = 0;
    while (w_p != w_end && word_query_len < n) {
      utf8_next(w_p);
      ++word_query_len;
    }
    std::string word_query = gram_encode(w_beg, w_p);

    for (const char* context_ptr = context_query.c_str();
         context_len > 0;
         --context_len, context_ptr = next_unicode(context_ptr)) {
      std::string sub_ctx(context_ptr, context_query.c_str() + context_query.length() - context_ptr);
      int num_results = lookup(sub_ctx, word_query, matches);
      for (int i = 0; i < num_results; ++i) {
        const auto& match = matches[i];
        int match_len = static_cast<int>(unicode_length(word_query, match.length));
        int collocation_len = context_len + match_len;
        bool whole = (context_ptr == context_query.c_str() && match.length == word_query.length());
        double scaled = match.value >= 0 ? double(match.value) / kValueScale : -1.0;
        double pen = (collocation_len >= collocation_min_length || whole)
                         ? collocation_penalty
                         : weak_collocation_penalty;
        if (scaled + pen > result) result = scaled + pen;
      }
    }
    if (is_rear) {
      int word_len = utf8_distance(w_beg, w_end);
      if (word_query_len == word_len && lookup(word_query, "$", matches) > 0) {
        double scaled = matches[0].value >= 0 ? double(matches[0].value) / kValueScale : -1.0;
        if (scaled + rear_penalty > result) result = scaled + rear_penalty;
      }
    }
    return result;
  }
};

}  // namespace hakka_gram

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "Usage:\n"
              << "  hakka_gram_tool build <in.tsv|-> <out.gram>\n"
              << "  hakka_gram_tool query <model.gram> <context> <word> [is_rear=0] [max_len=4] [min_len=2] [col_pen=-12] [non_pen=-12] [rear_pen=-18]\n"
              << "  hakka_gram_tool batch_query <model.gram> [max_len=4] [min_len=2] [col_pen=-12] [non_pen=-12] [rear_pen=-18]\n";
    return 1;
  }
  std::string cmd = argv[1];
  if (cmd == "build") {
    if (argc < 4) return 1;
    return hakka_gram::build_gram_file(argv[2], argv[3]) ? 0 : 1;
  }
  if (cmd == "query") {
    if (argc < 5) return 1;
    hakka_gram::GramReader gr;
    if (!gr.load(argv[2])) {
      std::cerr << "ERROR: failed to load " << argv[2] << "\n";
      return 1;
    }
    bool is_rear = (argc > 5 && std::stoi(argv[5]) != 0);
    if (argc > 6) gr.collocation_max_length = std::stoi(argv[6]);
    if (argc > 7) gr.collocation_min_length = std::stoi(argv[7]);
    if (argc > 8) gr.collocation_penalty = std::stod(argv[8]);
    if (argc > 9) gr.non_collocation_penalty = std::stod(argv[9]);
    if (argc > 10) gr.rear_penalty = std::stod(argv[10]);
    double sc = gr.query(argv[3], argv[4], is_rear);
    std::printf("%.6f\n", sc);
    return 0;
  }
  if (cmd == "batch_query") {
    hakka_gram::GramReader gr;
    if (!gr.load(argv[2])) {
      std::cerr << "ERROR: failed to load " << argv[2] << "\n";
      return 1;
    }
    if (argc > 3) gr.collocation_max_length = std::stoi(argv[3]);
    if (argc > 4) gr.collocation_min_length = std::stoi(argv[4]);
    if (argc > 5) gr.collocation_penalty = std::stod(argv[5]);
    if (argc > 6) gr.non_collocation_penalty = std::stod(argv[6]);
    if (argc > 7) gr.rear_penalty = std::stod(argv[7]);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      auto t1 = line.find('\t');
      if (t1 == std::string::npos) continue;
      auto t2 = line.find('\t', t1 + 1);
      std::string ctx = line.substr(0, t1);
      std::string wrd = (t2 == std::string::npos) ? line.substr(t1 + 1) : line.substr(t1 + 1, t2 - t1 - 1);
      bool rear = (t2 != std::string::npos && std::stoi(line.substr(t2 + 1)) != 0);
      std::printf("%.6f\n", gr.query(ctx, wrd, rear));
    }
    return 0;
  }
  return 1;
}
