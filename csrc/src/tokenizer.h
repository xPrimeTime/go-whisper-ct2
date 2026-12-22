#pragma once

#include <ctranslate2/vocabulary.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace whisper_ct2 {

// Immutable once loaded: concurrent transcriptions share one instance unlocked.
class ByteLevelBPETokenizer {
public:
  static ByteLevelBPETokenizer load(const std::string& path, const ctranslate2::Vocabulary& vocabulary);

  std::vector<size_t> encode(const std::string& text) const;
  std::string decode(const std::vector<size_t>& token_ids, size_t eot_token_id) const;

  // Splits token IDs into words and their constituent tokens, matching
  // faster-whisper's Tokenizer.split_to_word_tokens (tokenizer.py:150-211).
  // CJK languages (zh/ja/th/lo/my/yue) split on unicode boundaries; others on
  // spaces/punctuation.
  std::pair<std::vector<std::string>, std::vector<std::vector<size_t>>>
  split_to_word_tokens(const std::vector<size_t>& tokens,
                       const std::string& language_code) const;

  size_t token_to_id(const std::string& token) const;
  bool contains_token(const std::string& token) const;

  size_t eot_id() const { return _eot_id; }

  size_t start_of_transcript_id() const { return _start_of_transcript_id; }
  size_t start_of_prev_id() const { return _start_of_prev_id; }
  size_t transcribe_id() const { return _transcribe_id; }
  size_t translate_id() const { return _translate_id; }
  size_t no_timestamps_id() const { return _no_timestamps_id; }
  size_t timestamp_begin_id() const { return _timestamp_begin_id; }

private:
  using merge_pair_t = std::pair<std::string, std::string>;

  struct merge_pair_hash_t {
    size_t operator()(const merge_pair_t& pair) const noexcept;
  };

  explicit ByteLevelBPETokenizer(const ctranslate2::Vocabulary& vocabulary);

  std::vector<std::string> pretokenize(const std::string& text) const;
  std::vector<size_t> encode_piece(const std::string& piece) const;
  std::vector<std::string> bpe(const std::string& mapped_piece) const;
  std::string map_bytes_to_unicode(const std::string& bytes) const;

  std::pair<std::vector<std::string>, std::vector<std::vector<size_t>>>
  split_tokens_on_unicode(const std::vector<size_t>& tokens) const;
  std::pair<std::vector<std::string>, std::vector<std::vector<size_t>>>
  split_tokens_on_spaces(const std::vector<size_t>& tokens) const;

  static std::string utf8_from_codepoint(uint32_t cp);
  static std::vector<std::string> split_utf8_codepoints(const std::string& text);
  static bool is_complete_utf8(const std::string& bytes);

  const ctranslate2::Vocabulary* _vocabulary;
  std::unordered_map<merge_pair_t, size_t, merge_pair_hash_t> _merge_ranks;
  std::string _byte_encoder[256];
  std::unordered_map<std::string, uint8_t> _byte_decoder;

  size_t _start_of_transcript_id = 0;
  size_t _start_of_prev_id = 0;
  size_t _transcribe_id = 0;
  size_t _translate_id = 0;
  size_t _no_timestamps_id = 0;
  size_t _timestamp_begin_id = 0;
  size_t _eot_id = 0;
};

}  // namespace whisper_ct2
