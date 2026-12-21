#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwedit::text {

// Zero-Python HuggingFace ByteLevel BPE tokenizer (supports Qwen2 / Qwen3 / Qwen3.5 / Qwen3-VL).
class BpeTokenizer {
 public:
  static BpeTokenizer load(const std::filesystem::path& tokenizer_json_path);

  [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text,
                                                 bool allow_special = true) const;

  // Formats and encodes a user prompt using Qwen3.5 MOSS-Image chat template:
  //   <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n
  [[nodiscard]] std::vector<std::int32_t> encode_moss_prompt(std::string_view prompt,
                                                             std::size_t max_len = 4096) const;

  [[nodiscard]] std::string decode(const std::vector<std::int32_t>& ids) const;
  [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_token_.size(); }

 private:
  void encode_piece(std::string_view utf8_piece, std::vector<std::int32_t>& out) const;

  std::unordered_map<std::string, std::int32_t> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, std::int32_t> merge_ranks_;  // "a\x01b" -> rank
  std::unordered_map<std::string, std::int32_t> special_to_id_;
  std::size_t max_special_len_ = 0;
  bool use_nfc_ = true;
};

}  // namespace qwedit::text
