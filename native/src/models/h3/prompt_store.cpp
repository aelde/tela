#include "models/h3/prompt_store.h"

#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "h3/engine.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace h3::engine::prompt_store {
namespace {

namespace fs = std::filesystem;

constexpr char k_magic[8] = {'T', 'E', 'L', 'A', 'P', 'R', 'M', '1'};
constexpr std::uint32_t k_format_version = 1;
constexpr std::size_t k_min_free_bytes = std::size_t(1) << 30;

struct Header {
  char magic[8];
  std::uint32_t version, pad;
  Key key;
  std::uint64_t state_count, tag_bytes, keep_bytes;
};
static_assert(sizeof(Header) == 72);

struct Stamp {
  std::uint64_t bytes = 0, mtime = 0;
};

std::optional<Stamp> stamp(const fs::path& path) {
  std::error_code ec;
  const std::uintmax_t bytes = fs::file_size(path, ec);
  if (ec) return std::nullopt;
  const fs::file_time_type mtime = fs::last_write_time(path, ec);
  if (ec) return std::nullopt;
  return Stamp{bytes, static_cast<std::uint64_t>(mtime.time_since_epoch().count())};
}

void hash_bytes(Sha256& h, const void* data, std::size_t bytes) {
  h.update_val(std::uint64_t(bytes));
  if (bytes > 0) h.update(data, bytes);
}

void hash_picture(Sha256& h, const text_encoder::Picture& pic) {
  h.update_val(pic.h).update_val(pic.w).update_val(pic.label_index);
  hash_bytes(h, pic.vision_keep.data(), pic.vision_keep.size());
  hash_bytes(h, pic.rgb, pic.rgb ? std::size_t(pic.h) * pic.w * 3 : 0);
}

fs::path entry_path(const fs::path& dir, const Key& key) {
  static constexpr char k_hex[] = "0123456789abcdef";
  std::string name(key.size() * 2, '\0');
  for (std::size_t i = 0; i < key.size(); ++i) {
    name[2 * i] = k_hex[key[i] >> 4];
    name[2 * i + 1] = k_hex[key[i] & 0xFu];
  }
  return dir / (name + ".bin");
}

bool write_all(std::FILE* fp, const void* data, std::size_t bytes) {
  return bytes == 0 || std::fwrite(data, 1, bytes, fp) == bytes;
}

bool read_all(std::ifstream& in, void* data, std::size_t bytes) {
  return bytes == 0 || bool(in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes)));
}

void evict(const fs::path& dir, std::uintmax_t budget_bytes) {
  struct Entry {
    fs::path path;
    fs::file_time_type mtime;
    std::uintmax_t bytes = 0;
  };
  std::vector<Entry> entries;
  std::uintmax_t total = 0;
  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
    std::error_code file_ec;
    if (e.path().extension() != ".bin" || !e.is_regular_file(file_ec) || file_ec) continue;
    const std::uintmax_t bytes = e.file_size(file_ec);
    const fs::file_time_type mtime = e.last_write_time(file_ec);
    if (file_ec) continue;
    entries.push_back({e.path(), mtime, bytes});
    total += bytes;
  }
  if (total <= budget_bytes) return;
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
  for (const Entry& e : entries) {
    if (total <= budget_bytes) break;
    std::error_code file_ec;
    if (fs::remove(e.path, file_ec) && !file_ec) total -= e.bytes;
  }
}

bool write_entry(const fs::path& tmp, const Key& key, const Prompt& prompt) {
  std::FILE* fp = os::open_file_write(tmp);
  if (!fp) return false;
  bool ok = false;
  try {
    Header hdr{};
    std::memcpy(hdr.magic, k_magic, sizeof(k_magic));
    hdr.version = k_format_version, hdr.key = key;
    hdr.state_count = prompt.states.size(), hdr.tag_bytes = prompt.tags.size(), hdr.keep_bytes = prompt.keep.size();
    ok = write_all(fp, &hdr, sizeof(hdr)) &&
         write_all(fp, prompt.states.data(), prompt.states.size() * sizeof(__nv_bfloat16)) &&
         write_all(fp, prompt.tags.data(), prompt.tags.size()) &&
         write_all(fp, prompt.keep.data(), prompt.keep.size()) && std::fflush(fp) == 0;
    if (ok) os::sync_file(fp, tmp);
  } catch (const std::exception&) {
    ok = false;
  }
  return std::fclose(fp) == 0 && ok;
}

}

fs::path default_root() {
  const fs::path root = parse::default_cache_dir();
  return root.empty() ? fs::path{} : root / "prompts";
}

std::optional<Key> key(const Encoder& encoder, std::span<const text_encoder::Picture> sheets,
                       const text_encoder::Clip& clip, std::string_view picture_label) {
  if (clip.capture_saliency) return std::nullopt;
  const std::optional<Stamp> weights = stamp(encoder.checkpoint);
  const std::optional<Stamp> vocab = stamp(encoder.tokenizer / "vocab.json");
  if (!weights || !vocab) return std::nullopt;
  const std::u8string weights_name = encoder.checkpoint.filename().u8string();

  Sha256 h;
  h.update(k_magic, sizeof(k_magic)).update_val(k_format_version).update_len_str(H3_VERSION);
  hash_bytes(h, weights_name.data(), weights_name.size());
  h.update_val(weights->bytes).update_val(weights->mtime).update_val(vocab->bytes).update_val(vocab->mtime);
  h.update_val(static_cast<std::uint8_t>(encoder.precision)).update_len_str(picture_label);
  h.update_val(std::uint64_t(sheets.size()));
  for (const text_encoder::Picture& pic : sheets) hash_picture(h, pic);
  h.update_len_str(clip.prompt).update_val(clip.standalone_audio_count);
  h.update_val(std::uint64_t(clip.prefix_segments.size()));
  for (const std::string& segment : clip.prefix_segments) h.update_len_str(segment);
  h.update_val(std::uint64_t(clip.videos.size()));
  for (const text_encoder::Video& video : clip.videos) {
    h.update_val(video.has_soundtrack).update_val(video.label_index).update_val(video.audio_label_index);
    hash_bytes(h, video.vision_keep.data(), video.vision_keep.size());
    h.update_val(std::uint64_t(video.frames.size()));
    for (const text_encoder::Picture& frame : video.frames) hash_picture(h, frame);
  }
  return h.digest();
}

std::optional<Prompt> load(const fs::path& dir, const Key& key) {
  if (dir.empty()) return std::nullopt;
  const fs::path path = entry_path(dir, key);
  std::error_code ec;
  const std::uintmax_t file_bytes = fs::file_size(path, ec);
  if (ec) return std::nullopt;

  Prompt out;
  bool ok = false;
  {
    std::ifstream in(path, std::ios::binary);
    Header hdr{};
    if (in && file_bytes >= sizeof(hdr) && read_all(in, &hdr, sizeof(hdr))) {
      const std::uintmax_t payload = file_bytes - sizeof(hdr);
      const bool is_sized = hdr.state_count <= payload / sizeof(__nv_bfloat16) && hdr.tag_bytes <= payload &&
                            hdr.keep_bytes <= payload &&
                            hdr.state_count * sizeof(__nv_bfloat16) + hdr.tag_bytes + hdr.keep_bytes == payload;
      if (std::memcmp(hdr.magic, k_magic, sizeof(k_magic)) == 0 && hdr.version == k_format_version &&
          hdr.key == key && is_sized) {
        out.states.resize(hdr.state_count);
        out.tags.resize(hdr.tag_bytes);
        out.keep.resize(hdr.keep_bytes);
        ok = read_all(in, out.states.data(), out.states.size() * sizeof(__nv_bfloat16)) &&
             read_all(in, out.tags.data(), out.tags.size()) && read_all(in, out.keep.data(), out.keep.size());
      }
    }
  }
  if (!ok) {
    fs::remove(path, ec);
    return std::nullopt;
  }
  fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
  return out;
}

bool save(const fs::path& dir, const Key& key, const Prompt& prompt, std::size_t max_bytes) {
  const std::size_t entry_bytes = sizeof(Header) + prompt.states.size() * sizeof(__nv_bfloat16) +
                                  prompt.tags.size() + prompt.keep.size();
  if (dir.empty() || entry_bytes > max_bytes) return false;
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) return false;
  quant::sweep_stale_temps(dir, "prompt_store");
  const fs::space_info space = fs::space(dir, ec);
  if (ec || space.available < entry_bytes + k_min_free_bytes) return false;
  evict(dir, max_bytes - entry_bytes);

  static std::atomic<std::uint64_t> seq{0};
  const fs::path path = entry_path(dir, key);
  fs::path tmp = path;
  tmp += std::format(".tmp.{}.{}", os::process_id(), seq.fetch_add(1, std::memory_order_relaxed));
  bool ok = write_entry(tmp, key, prompt);
  if (ok) {
    try {
      os::atomic_replace(tmp, path, true);
    } catch (const std::exception&) {
      ok = false;
    }
  }
  if (!ok) fs::remove(tmp, ec);
  return ok;
}

}
