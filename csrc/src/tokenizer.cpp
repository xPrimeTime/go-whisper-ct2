#include "tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace whisper_ct2 {

namespace {

struct codepoint_span_t {
  uint32_t cp;
  size_t byte_start;
  size_t byte_end;
};

std::vector<codepoint_span_t> decode_utf8_spans(const std::string& text) {
  std::vector<codepoint_span_t> spans;
  spans.reserve(text.size());

  for (size_t i = 0; i < text.size();) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    uint32_t cp = 0;
    size_t width = 1;

    if (c < 0x80) {
      cp = c;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
      cp = ((c & 0x1F) << 6) |
           (static_cast<unsigned char>(text[i + 1]) & 0x3F);
      width = 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
      cp = ((c & 0x0F) << 12) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 2]) & 0x3F);
      width = 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
      cp = ((c & 0x07) << 18) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 3]) & 0x3F);
      width = 4;
    } else {
      cp = c;
    }

    spans.push_back({cp, i, i + width});
    i += width;
  }

  return spans;
}

bool is_unicode_whitespace(uint32_t cp) {
  if (cp < 128) {
    return std::isspace(static_cast<unsigned char>(cp)) != 0;
  }

  switch (cp) {
    case 0x00A0:
    case 0x1680:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
      return true;
    default:
      break;
  }

  return cp >= 0x2000 && cp <= 0x200A;
}

bool is_unicode_digit(uint32_t cp) {
  return cp >= '0' && cp <= '9';
}

bool is_non_ascii_punctuation(uint32_t cp) {
  if ((cp >= 0x2000 && cp <= 0x206F) ||
      (cp >= 0x2E00 && cp <= 0x2E7F) ||
      (cp >= 0x3000 && cp <= 0x303F) ||
      (cp >= 0xFF00 && cp <= 0xFF65)) {
    return true;
  }

  switch (cp) {
    case 0x00AB:
    case 0x00BB:
    case 0x2014:
    case 0x2018:
    case 0x2019:
    case 0x201C:
    case 0x201D:
    case 0x2026:
      return true;
    default:
      return false;
  }
}

bool is_unicode_letter(uint32_t cp) {
  if (cp < 128) {
    return std::isalpha(static_cast<unsigned char>(cp)) != 0;
  }

  return !is_unicode_whitespace(cp) &&
         !is_unicode_digit(cp) &&
         !is_non_ascii_punctuation(cp);
}

}  // namespace

size_t ByteLevelBPETokenizer::merge_pair_hash_t::operator()(const merge_pair_t& pair) const noexcept {
  const auto h1 = std::hash<std::string>{}(pair.first);
  const auto h2 = std::hash<std::string>{}(pair.second);
  return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
}

ByteLevelBPETokenizer::ByteLevelBPETokenizer(const ctranslate2::Vocabulary& vocabulary)
  : _vocabulary(&vocabulary) {
}

ByteLevelBPETokenizer ByteLevelBPETokenizer::load(
  const std::string& path,
  const ctranslate2::Vocabulary& vocabulary
) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open tokenizer file: " + path);
  }

  nlohmann::json json;
  in >> json;

  ByteLevelBPETokenizer tokenizer(vocabulary);

  std::vector<int> bs;
  bs.reserve(256);
  for (int b = static_cast<int>('!'); b <= static_cast<int>('~'); ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);

  std::vector<int> cs = bs;
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + extra);
      ++extra;
    }
  }

  for (size_t i = 0; i < bs.size(); ++i) {
    const std::string encoded = utf8_from_codepoint(static_cast<uint32_t>(cs[i]));
    tokenizer._byte_encoder[bs[i]] = encoded;
    tokenizer._byte_decoder.emplace(encoded, static_cast<uint8_t>(bs[i]));
  }

  const auto& merges = json.at("model").at("merges");
  for (size_t i = 0; i < merges.size(); ++i) {
    // Older files store "a b", newer ones ["a", "b"].
    const auto& entry = merges.at(i);
    if (entry.is_array()) {
      tokenizer._merge_ranks.emplace(
        std::make_pair(entry.at(0).get<std::string>(), entry.at(1).get<std::string>()), i);
      continue;
    }
    const std::string merge = entry.get<std::string>();
    const size_t split = merge.find(' ');
    if (split == std::string::npos) {
      continue;
    }
    tokenizer._merge_ranks.emplace(
      std::make_pair(merge.substr(0, split), merge.substr(split + 1)),
      i
    );
  }

  tokenizer._start_of_transcript_id = tokenizer.token_to_id("<|startoftranscript|>");
  tokenizer._start_of_prev_id = tokenizer.token_to_id("<|startofprev|>");
  tokenizer._transcribe_id = tokenizer.token_to_id("<|transcribe|>");
  tokenizer._translate_id = tokenizer.token_to_id("<|translate|>");
  tokenizer._no_timestamps_id = tokenizer.token_to_id("<|notimestamps|>");
  tokenizer._timestamp_begin_id = tokenizer._no_timestamps_id + 1;
  tokenizer._eot_id = tokenizer.token_to_id("<|endoftext|>");

  return tokenizer;
}

std::vector<size_t> ByteLevelBPETokenizer::encode(const std::string& text) const {
  std::vector<size_t> ids;
  const auto pieces = pretokenize(text);
  for (const auto& piece : pieces) {
    const auto piece_ids = encode_piece(piece);
    ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
  }
  return ids;
}

std::string ByteLevelBPETokenizer::decode(const std::vector<size_t>& token_ids, size_t eot_token_id) const {
  std::string merged;
  for (size_t token_id : token_ids) {
    if (token_id >= eot_token_id) {
      continue;
    }
    merged += _vocabulary->to_token(token_id);
  }

  std::string bytes;
  for (const auto& symbol : split_utf8_codepoints(merged)) {
    auto it = _byte_decoder.find(symbol);
    if (it != _byte_decoder.end()) {
      bytes.push_back(static_cast<char>(it->second));
    } else {
      bytes += symbol;
    }
  }

  return bytes;
}

size_t ByteLevelBPETokenizer::token_to_id(const std::string& token) const {
  return _vocabulary->to_id(token, false);
}

bool ByteLevelBPETokenizer::contains_token(const std::string& token) const {
  return _vocabulary->contains(token);
}

std::vector<std::string> ByteLevelBPETokenizer::pretokenize(const std::string& text) const {
  const auto spans = decode_utf8_spans(text);
  std::vector<std::string> pieces;

  static const std::vector<std::string> contractions = {
    "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"
  };

  for (size_t i = 0; i < spans.size();) {
    const size_t start_i = i;

    for (const auto& contraction : contractions) {
      if (text.compare(spans[i].byte_start, contraction.size(), contraction) == 0) {
        pieces.push_back(contraction);
        i += decode_utf8_spans(contraction).size();
        goto next_piece;
      }
    }

    if (spans[i].cp == ' ' && i + 1 < spans.size() && !is_unicode_whitespace(spans[i + 1].cp)) {
      const size_t token_start = spans[i].byte_start;
      size_t j = i + 1;

      if (is_unicode_letter(spans[j].cp)) {
        while (j < spans.size() && is_unicode_letter(spans[j].cp)) {
          ++j;
        }
      } else if (is_unicode_digit(spans[j].cp)) {
        while (j < spans.size() && is_unicode_digit(spans[j].cp)) {
          ++j;
        }
      } else {
        while (j < spans.size() &&
               !is_unicode_whitespace(spans[j].cp) &&
               !is_unicode_letter(spans[j].cp) &&
               !is_unicode_digit(spans[j].cp)) {
          ++j;
        }
      }

      pieces.push_back(text.substr(token_start, spans[j - 1].byte_end - token_start));
      i = j;
      continue;
    }

    if (is_unicode_letter(spans[i].cp)) {
      size_t j = i + 1;
      while (j < spans.size() && is_unicode_letter(spans[j].cp)) {
        ++j;
      }
      pieces.push_back(text.substr(spans[i].byte_start, spans[j - 1].byte_end - spans[i].byte_start));
      i = j;
      continue;
    }

    if (is_unicode_digit(spans[i].cp)) {
      size_t j = i + 1;
      while (j < spans.size() && is_unicode_digit(spans[j].cp)) {
        ++j;
      }
      pieces.push_back(text.substr(spans[i].byte_start, spans[j - 1].byte_end - spans[i].byte_start));
      i = j;
      continue;
    }

    if (!is_unicode_whitespace(spans[i].cp)) {
      size_t j = i + 1;
      while (j < spans.size() &&
             !is_unicode_whitespace(spans[j].cp) &&
             !is_unicode_letter(spans[j].cp) &&
             !is_unicode_digit(spans[j].cp)) {
        ++j;
      }
      pieces.push_back(text.substr(spans[i].byte_start, spans[j - 1].byte_end - spans[i].byte_start));
      i = j;
      continue;
    }

    {
      if (spans[i].cp == ' ') {
        size_t j = i + 1;
        while (j < spans.size() && spans[j].cp == ' ') {
          ++j;
        }

        if (j < spans.size() && !is_unicode_whitespace(spans[j].cp)) {
          while (i + 1 < j) {
            pieces.emplace_back(" ");
            ++i;
          }
          continue;
        }
      }

      size_t j = i + 1;
      while (j < spans.size() && is_unicode_whitespace(spans[j].cp)) {
        ++j;
      }
      pieces.push_back(text.substr(spans[i].byte_start, spans[j - 1].byte_end - spans[i].byte_start));
      i = j;
    }

next_piece:
    if (i == start_i) {
      ++i;
    }
  }

  return pieces;
}

std::vector<size_t> ByteLevelBPETokenizer::encode_piece(const std::string& piece) const {
  const std::string mapped = map_bytes_to_unicode(piece);

  std::vector<size_t> ids;
  const auto symbols = bpe(mapped);
  ids.reserve(symbols.size());
  for (const auto& symbol : symbols) {
    ids.push_back(_vocabulary->to_id(symbol, false));
  }

  return ids;
}

std::vector<std::string> ByteLevelBPETokenizer::bpe(const std::string& mapped_piece) const {
  auto word = split_utf8_codepoints(mapped_piece);
  if (word.empty()) {
    return {};
  }

  while (word.size() > 1) {
    size_t best_rank = std::numeric_limits<size_t>::max();
    size_t best_pos = word.size();

    for (size_t i = 0; i + 1 < word.size(); ++i) {
      auto it = _merge_ranks.find(std::make_pair(word[i], word[i + 1]));
      if (it != _merge_ranks.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = i;
      }
    }

    if (best_pos == word.size()) {
      break;
    }

    word[best_pos] += word[best_pos + 1];
    word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
  }

  return word;
}

std::string ByteLevelBPETokenizer::map_bytes_to_unicode(const std::string& bytes) const {
  std::string mapped;
  for (unsigned char c : bytes) {
    mapped += _byte_encoder[c];
  }
  return mapped;
}

std::string ByteLevelBPETokenizer::utf8_from_codepoint(uint32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::vector<std::string> ByteLevelBPETokenizer::split_utf8_codepoints(const std::string& text) {
  std::vector<std::string> pieces;
  const auto spans = decode_utf8_spans(text);
  pieces.reserve(spans.size());
  for (const auto& span : spans) {
    pieces.push_back(text.substr(span.byte_start, span.byte_end - span.byte_start));
  }
  return pieces;
}

// Returns true if the byte string is well-formed UTF-8 that ends exactly on a
// codepoint boundary (no truncated trailing multibyte sequence). Used to detect
// when an accumulated token group decodes to complete unicode, mirroring
// faster-whisper's replacement-character check in split_tokens_on_unicode.
bool ByteLevelBPETokenizer::is_complete_utf8(const std::string& bytes) {
  size_t i = 0;
  while (i < bytes.size()) {
    const unsigned char c = static_cast<unsigned char>(bytes[i]);
    size_t width;
    if (c < 0x80) {
      width = 1;
    } else if ((c & 0xE0) == 0xC0) {
      width = 2;
    } else if ((c & 0xF0) == 0xE0) {
      width = 3;
    } else if ((c & 0xF8) == 0xF0) {
      width = 4;
    } else {
      return false;  // invalid lead byte
    }
    if (i + width > bytes.size()) {
      return false;  // truncated trailing sequence
    }
    for (size_t k = 1; k < width; ++k) {
      if ((static_cast<unsigned char>(bytes[i + k]) & 0xC0) != 0x80) {
        return false;  // bad continuation byte
      }
    }
    i += width;
  }
  return true;
}

std::pair<std::vector<std::string>, std::vector<std::vector<size_t>>>
ByteLevelBPETokenizer::split_tokens_on_unicode(const std::vector<size_t>& tokens) const {
  std::vector<std::string> words;
  std::vector<std::vector<size_t>> word_tokens;
  std::vector<size_t> current;

  for (size_t token : tokens) {
    current.push_back(token);
    std::string decoded = decode(current, _eot_id);
    // Special tokens (>= eot) decode to empty, which is "complete".
    if (is_complete_utf8(decoded)) {
      words.push_back(decoded);
      word_tokens.push_back(current);
      current.clear();
    }
  }

  if (!current.empty()) {
    words.push_back(decode(current, _eot_id));
    word_tokens.push_back(current);
  }

  return {words, word_tokens};
}

std::pair<std::vector<std::string>, std::vector<std::vector<size_t>>>
ByteLevelBPETokenizer::split_tokens_on_spaces(const std::vector<size_t>& tokens) const {
  auto unicode_split = split_tokens_on_unicode(tokens);
  const auto& subwords = unicode_split.first;
  const auto& subword_tokens_list = unicode_split.second;

  static const std::string punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

  std::vector<std::string> words;
  std::vector<std::vector<size_t>> word_tokens;

  for (size_t i = 0; i < subwords.size(); ++i) {
    const std::string& subword = subwords[i];
    const std::vector<size_t>& sub_tokens = subword_tokens_list[i];

    const bool special = !sub_tokens.empty() && sub_tokens[0] >= _eot_id;
    const bool with_space = !subword.empty() && subword[0] == ' ';

    std::string trimmed = subword;
    size_t b = 0;
    while (b < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[b]))) ++b;
    size_t e = trimmed.size();
    while (e > b && std::isspace(static_cast<unsigned char>(trimmed[e - 1]))) --e;
    trimmed = trimmed.substr(b, e - b);
    const bool is_punct = trimmed.size() == 1 &&
                          punctuation.find(trimmed[0]) != std::string::npos;

    if (special || with_space || is_punct || words.empty()) {
      words.push_back(subword);
      word_tokens.push_back(sub_tokens);
    } else {
      words.back() += subword;
      word_tokens.back().insert(word_tokens.back().end(),
                                sub_tokens.begin(), sub_tokens.end());
    }
  }

  return {words, word_tokens};
}

std::pair<std::vector<std::string>, std::vector<std::vector<size_t>>>
ByteLevelBPETokenizer::split_to_word_tokens(const std::vector<size_t>& tokens,
                                            const std::string& language_code) const {
  if (language_code == "zh" || language_code == "ja" || language_code == "th" ||
      language_code == "lo" || language_code == "my" || language_code == "yue") {
    return split_tokens_on_unicode(tokens);
  }
  return split_tokens_on_spaces(tokens);
}

}  // namespace whisper_ct2
