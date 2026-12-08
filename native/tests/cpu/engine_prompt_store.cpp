#include "check.h"
#include "models/h3/prompt_store.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace h3;
using check::require;
namespace store = engine::prompt_store;

constexpr std::string_view k_label = "<Picture %d>: ";

void write_file(const fs::path& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << bytes;
  require(bool(out), "cannot write " + path.string());
}

struct Fixture {
  fs::path root, dir;
  store::Encoder encoder;
  std::vector<std::uint8_t> rgb = std::vector<std::uint8_t>(std::size_t(4) * 2 * 3, 17);

  explicit Fixture(const std::string& name) : root(check::scratch(name)), dir(root / "prompts") {
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "tokenizer");
    write_file(root / "text.safetensors", std::string(64, 'w'));
    write_file(root / "tokenizer" / "vocab.json", "{}");
    encoder = {root / "text.safetensors", root / "tokenizer", text_encoder::WeightPrecision::w4a8};
  }
  ~Fixture() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;

  std::vector<text_encoder::Picture> sheets() const { return {{rgb.data(), 2, 4, {1, 0}, 1}}; }

  static text_encoder::Clip clip(const std::string& suffix = "") {
    text_encoder::Clip c;
    c.prompt = "a calm studio portrait" + suffix;
    return c;
  }

  store::Key key_of(const std::vector<text_encoder::Picture>& pics, const text_encoder::Clip& c,
                    std::string_view label = k_label) const {
    const std::optional<store::Key> k = store::key(encoder, pics, c, label);
    require(k.has_value(), "key must exist when the encoder files exist");
    return *k;
  }

  std::vector<fs::path> entries() const {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) out.push_back(e.path());
    return out;
  }

  fs::path save_new(const store::Key& key, const engine::Prompt& prompt, std::size_t max_bytes = store::k_max_bytes) {
    const std::vector<fs::path> before = entries();
    require(store::save(dir, key, prompt, max_bytes), "save must succeed in a writable directory");
    for (const fs::path& p : entries())
      if (std::find(before.begin(), before.end(), p) == before.end()) return p;
    throw std::runtime_error("save did not create a new entry");
  }
};

engine::Prompt sample_prompt(int rows, int seed) {
  engine::Prompt p;
  for (int i = 0; i < rows * 8; ++i) p.states.push_back(__float2bfloat16(float(i % 97) * 0.25f - float(seed)));
  for (int i = 0; i < rows; ++i) p.tags.push_back(std::uint8_t(seed + i));
  p.keep = {1, 0, 1};
  return p;
}

bool same_bits(const engine::Prompt& a, const engine::Prompt& b) {
  return a.states.size() == b.states.size() &&
         std::memcmp(a.states.data(), b.states.data(), a.states.size() * sizeof(__nv_bfloat16)) == 0 &&
         a.tags == b.tags && a.keep == b.keep;
}

void test_key_covers_every_encoder_input() {
  Fixture f("prompt-store-key");
  const std::vector<text_encoder::Picture> pics = f.sheets();
  const text_encoder::Clip clip = Fixture::clip();
  const store::Key base = f.key_of(pics, clip);
  require(base == f.key_of(f.sheets(), Fixture::clip()), "identical inputs must give identical keys");

  const auto differs = [&](const std::string& what, const std::function<store::Key()>& variant) {
    require(variant() != base, what + " must change the key");
  };
  differs("prompt text", [&] { return f.key_of(pics, Fixture::clip(".")); });
  differs("picture label template", [&] { return f.key_of(pics, clip, "Picture %d: "); });
  differs("picture count", [&] { return f.key_of({}, clip); });
  differs("picture pixels", [&] {
    std::vector<std::uint8_t> rgb = f.rgb;
    rgb.back() ^= 1;
    std::vector<text_encoder::Picture> p = pics;
    p[0].rgb = rgb.data();
    return f.key_of(p, clip);
  });
  differs("picture size", [&] { auto p = pics; p[0].h = 1; return f.key_of(p, clip); });
  differs("picture label index", [&] { auto p = pics; p[0].label_index = 2; return f.key_of(p, clip); });
  differs("picture vision keep", [&] { auto p = pics; p[0].vision_keep = {1, 1}; return f.key_of(p, clip); });
  differs("standalone audio count", [&] { auto c = clip; c.standalone_audio_count = 1; return f.key_of(pics, c); });
  differs("prefix segments", [&] { auto c = clip; c.prefix_segments = {"<Picture 1>: "}; return f.key_of(pics, c); });
  differs("guide video", [&] { auto c = clip; c.videos.push_back({}); return f.key_of(pics, c); });

  text_encoder::Clip silent = clip;
  silent.videos.push_back({});
  text_encoder::Clip sound = silent;
  sound.videos[0].has_soundtrack = true;
  require(f.key_of(pics, silent) != f.key_of(pics, sound), "guide soundtrack must change the key");
  text_encoder::Clip framed = silent;
  framed.videos[0].frames = pics;
  require(f.key_of(pics, silent) != f.key_of(pics, framed), "guide frames must change the key");

  differs("weight precision", [&] {
    store::Encoder e = f.encoder;
    e.precision = text_encoder::WeightPrecision::int8;
    return *store::key(e, pics, clip, k_label);
  });
  differs("text encoder file", [&] {
    write_file(f.encoder.checkpoint, std::string(65, 'w'));
    return f.key_of(pics, clip);
  });

  text_encoder::Clip saliency = clip;
  saliency.capture_saliency = true;
  require(!store::key(f.encoder, pics, saliency, k_label), "saliency captures are never keyed");
  store::Encoder missing = f.encoder;
  missing.checkpoint = f.root / "absent.safetensors";
  require(!store::key(missing, pics, clip, k_label), "a missing text encoder disables the key");
  missing = f.encoder;
  missing.tokenizer = f.root / "absent";
  require(!store::key(missing, pics, clip, k_label), "a missing vocab.json disables the key");
}

void test_round_trip_and_rejects() {
  Fixture f("prompt-store-io");
  const store::Key key = f.key_of(f.sheets(), Fixture::clip());
  const store::Key other = f.key_of(f.sheets(), Fixture::clip("!"));
  const engine::Prompt prompt = sample_prompt(5, 3);

  require(!store::load(f.dir, key), "an empty store misses");
  const fs::path path = f.save_new(key, prompt);
  const std::optional<engine::Prompt> hit = store::load(f.dir, key);
  require(hit && same_bits(*hit, prompt), "load must return the saved bits");
  require(hit->attn_l24.empty() && hit->vision_rows.empty(), "saliency fields are never stored");
  require(f.entries().size() == 1 && path.extension() == ".bin", "save leaves one entry and no temp files");
  require(!store::load(f.dir, other), "another key misses");
  require(!store::load({}, key) && !store::save({}, key, prompt), "an empty directory disables the store");

  fs::resize_file(path, fs::file_size(path) - 1);
  require(!store::load(f.dir, key), "a truncated entry misses");
  require(!fs::exists(path), "a truncated entry is removed");

  require(f.save_new(key, prompt) == path, "re-save after a truncated entry");
  const fs::path other_path = f.save_new(other, sample_prompt(5, 9));
  fs::copy_file(other_path, path, fs::copy_options::overwrite_existing);
  require(!store::load(f.dir, key), "an entry whose header names another key misses");

  require(f.save_new(key, prompt) == path, "re-save after a mismatched entry");
  {
    std::fstream io(path, std::ios::binary | std::ios::in | std::ios::out);
    io.seekp(8);
    const char bad_version = 7;
    io.write(&bad_version, 1);
    require(bool(io), "cannot patch the format version");
  }
  require(!store::load(f.dir, key), "an entry from another format version misses");
}

void test_bound_evicts_least_recent() {
  Fixture f("prompt-store-bound");
  const auto key_n = [&](int n) { return f.key_of(f.sheets(), Fixture::clip(std::to_string(n))); };
  const engine::Prompt prompt = sample_prompt(64, 1);
  const fs::path p0 = f.save_new(key_n(0), prompt);
  const fs::path p1 = f.save_new(key_n(1), prompt);
  const std::size_t entry_bytes = std::size_t(fs::file_size(p0));
  const auto now = fs::file_time_type::clock::now();
  fs::last_write_time(p0, now - std::chrono::minutes(10));
  fs::last_write_time(p1, now - std::chrono::minutes(5));
  require(store::load(f.dir, key_n(0)).has_value(), "a hit refreshes the entry's recency");

  const std::size_t max_bytes = entry_bytes * 2 + entry_bytes / 2;
  const fs::path p2 = f.save_new(key_n(2), prompt, max_bytes);
  require(fs::exists(p0) && !fs::exists(p1) && fs::exists(p2), "the least recently used entry is evicted first");
  require(!store::save(f.dir, key_n(3), prompt, entry_bytes - 1), "an entry larger than the bound is not stored");
  require(f.entries().size() == 2, "a refused save leaves the store unchanged");
}

void test_concurrent_writers() {
  Fixture f("prompt-store-race");
  const store::Key key = f.key_of(f.sheets(), Fixture::clip());
  const engine::Prompt prompt = sample_prompt(256, 5);
  std::vector<std::thread> writers;
  std::vector<int> saved(8, 0);
  for (std::size_t i = 0; i < saved.size(); ++i)
    writers.emplace_back([&, i] { saved[i] = store::save(f.dir, key, prompt) ? 1 : 0; });
  for (std::thread& t : writers) t.join();
  require(std::find(saved.begin(), saved.end(), 1) != saved.end(), "at least one concurrent writer lands");
  const std::optional<engine::Prompt> hit = store::load(f.dir, key);
  require(hit && same_bits(*hit, prompt), "concurrent writers leave one intact entry");
  require(f.entries().size() == 1, "concurrent writers leave no temp files");
}

}

int main() {
  return check::run("engine_prompt_store", [] {
    test_key_covers_every_encoder_input();
    test_round_trip_and_rejects();
    test_bound_evicts_least_recent();
    test_concurrent_writers();
  });
}
