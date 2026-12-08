#pragma once

#include "models/h3/stages.h"
#include "models/qwen3vl/qwen3vl.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

namespace h3::engine::prompt_store {

inline constexpr std::size_t k_max_bytes = std::size_t(1) << 30;

using Key = std::array<std::uint8_t, 32>;

struct Encoder {
  std::filesystem::path checkpoint;
  std::filesystem::path tokenizer;
  text_encoder::WeightPrecision precision = text_encoder::WeightPrecision::int8;
};

std::filesystem::path default_root();

std::optional<Key> key(const Encoder& encoder, std::span<const text_encoder::Picture> sheets,
                       const text_encoder::Clip& clip, std::string_view picture_label);

std::optional<Prompt> load(const std::filesystem::path& dir, const Key& key);

bool save(const std::filesystem::path& dir, const Key& key, const Prompt& prompt,
          std::size_t max_bytes = k_max_bytes);

}
