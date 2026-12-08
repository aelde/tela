#include "core/spill_file.h"

#include "core/math.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace h3 {
namespace {

namespace fs = std::filesystem;

std::atomic<std::uint64_t> g_session_nonce{0};

std::string sanitize_tag(std::string_view tag) {
  std::string out;
  out.reserve(std::min<std::size_t>(tag.size(), 48));
  for (char c : tag) {
    if (out.size() >= 48) break;
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    out.push_back(ok ? c : '_');
  }
  return out.empty() ? std::string("spill") : out;
}

struct WriteFileGuard {
  fs::path path;
  std::FILE* fp = nullptr;
  bool keep = false;

  WriteFileGuard(fs::path p, std::FILE* f) noexcept : path(std::move(p)), fp(f) {}
  ~WriteFileGuard() noexcept {
    if (fp) std::fclose(fp);
    if (!keep && !path.empty()) {
      std::error_code ec;
      fs::remove(path, ec);
    }
  }
  WriteFileGuard(const WriteFileGuard&) = delete;
  WriteFileGuard& operator=(const WriteFileGuard&) = delete;
};

struct HostBufGuard {
  std::byte* ptr = nullptr;
  std::size_t bytes = 0;

  explicit HostBufGuard(std::size_t n) : ptr(static_cast<std::byte*>(os::alloc_host(n))), bytes(n) {}
  ~HostBufGuard() noexcept {
    if (ptr) os::free_host(ptr, bytes);
  }
  HostBufGuard(const HostBufGuard&) = delete;
  HostBufGuard& operator=(const HostBufGuard&) = delete;
};

void write_exact(std::FILE* fp, const void* buf, std::size_t len, const fs::path& path) {
  const auto* p = static_cast<const std::byte*>(buf);
  while (len > 0) {
    const std::size_t chunk = std::min(len, SpillSession::k_chunk_bytes);
    if (std::fwrite(p, 1, chunk, fp) != chunk)
      throw std::runtime_error("SpillSession: write failed for " + path.string());
    p += chunk;
    len -= chunk;
  }
}

void write_pad_and_close(WriteFileGuard& guard, std::size_t logical_bytes) {
  const std::size_t padded = round_up(logical_bytes, SpillSession::k_align_bytes);
  if (padded > logical_bytes) {
    static constexpr std::array<std::byte, SpillSession::k_align_bytes> k_zero{};
    write_exact(guard.fp, k_zero.data(), padded - logical_bytes, guard.path);
  }
  if (std::fflush(guard.fp) != 0) throw std::runtime_error("SpillSession: fflush failed for " + guard.path.string());
  os::drop_file_cache(guard.fp);
  std::FILE* fp = guard.fp;
  guard.fp = nullptr;
  if (std::fclose(fp) != 0) throw std::runtime_error("SpillSession: fclose failed for " + guard.path.string());
}

}

SpillSession::SpillSession(const fs::path& spill_root, std::size_t min_free_bytes) {
  if (spill_root.empty()) throw std::invalid_argument("SpillSession: empty spill_root");
  std::error_code ec;
  fs::create_directories(spill_root, ec);
  if (ec) throw std::runtime_error("SpillSession: cannot create " + spill_root.string() + ": " + ec.message());
  sweep_stale(spill_root);
  if (min_free_bytes > 0) {
    const fs::space_info sp = fs::space(spill_root, ec);
    if (ec || sp.available < min_free_bytes) {
      throw std::runtime_error("SpillSession: insufficient free space in " + spill_root.string());
    }
  }
  const std::uint64_t nonce =
      g_session_nonce.fetch_add(1, std::memory_order_relaxed) ^
      static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  dir_ = spill_root / ("run_" + std::to_string(os::process_id()) + "_" + std::to_string(nonce));
  fs::create_directories(dir_, ec);
  if (ec) throw std::runtime_error("SpillSession: cannot create session dir " + dir_.string() + ": " + ec.message());
  const fs::path probe = dir_ / ".writable";
  std::FILE* fp = os::open_file_write(probe);
  if (!fp) {
    fs::remove_all(dir_, ec);
    throw std::runtime_error("SpillSession: directory not writable: " + dir_.string());
  }
  std::fclose(fp);
  fs::remove(probe, ec);
}

SpillSession::~SpillSession() noexcept {
  unlink_all();
  if (!dir_.empty()) {
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }
}

fs::path SpillSession::next_file_path(std::string_view tag) {
  const std::uint64_t id = seq_.fetch_add(1, std::memory_order_relaxed);
  return dir_ / (std::to_string(id) + "_" + sanitize_tag(tag) + ".spill");
}

SpillRange SpillSession::finalize_file(const fs::path& path, std::size_t logical_bytes) {
  auto mf = std::make_shared<os::MappedFile>(path);
  mf->advise_dontneed();
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (closed_) {
      mf.reset();
      std::error_code ec;
      fs::remove(path, ec);
      throw std::runtime_error("SpillSession: session already closed");
    }
    files_.push_back(path);
  }
  bytes_written_.fetch_add(logical_bytes, std::memory_order_release);
  return {std::move(mf), 0, logical_bytes};
}

SpillRange SpillSession::write_host(std::string_view tag, const std::byte* data, std::size_t bytes) {
  if (bytes == 0) return {};
  if (!data) throw std::invalid_argument("SpillSession::write_host: null data");
  const fs::path path = next_file_path(tag);
  std::FILE* fp = os::open_file_write(path);
  if (!fp) throw std::runtime_error("SpillSession: cannot open " + path.string());
  WriteFileGuard guard(path, fp);
  write_exact(guard.fp, data, bytes, path);
  write_pad_and_close(guard, bytes);
  SpillRange out = finalize_file(path, bytes);
  guard.keep = true;
  return out;
}

SpillRange SpillSession::write_device(std::string_view tag, const void* dev_ptr, std::size_t bytes,
                                      cudaStream_t stream, PinnedUploader& bounce) {
  if (bytes == 0) return {};
  if (!dev_ptr) throw std::invalid_argument("SpillSession::write_device: null dev_ptr");
  const fs::path path = next_file_path(tag);
  std::FILE* fp = os::open_file_write(path);
  if (!fp) throw std::runtime_error("SpillSession: cannot open " + path.string());
  WriteFileGuard guard(path, fp);
  const std::size_t buf_bytes = std::min(bytes, k_chunk_bytes);
  HostBufGuard host_buf(buf_bytes);
  const auto* src = static_cast<const std::byte*>(dev_ptr);
  for (std::size_t off = 0; off < bytes; off += buf_bytes) {
    const std::size_t chunk = std::min(buf_bytes, bytes - off);
    bounce.download(host_buf.ptr, src + off, chunk, stream);
    write_exact(guard.fp, host_buf.ptr, chunk, path);
  }
  write_pad_and_close(guard, bytes);
  SpillRange out = finalize_file(path, bytes);
  guard.keep = true;
  return out;
}

void SpillSession::unlink_all() noexcept {
  std::vector<fs::path> to_remove;
  {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    to_remove.swap(files_);
  }
  std::error_code ec;
  for (const fs::path& p : to_remove) fs::remove(p, ec);
}

void SpillSession::sweep_stale(const fs::path& spill_root) noexcept {
  std::error_code ec;
  if (spill_root.empty() || !fs::is_directory(spill_root, ec)) return;
  for (const fs::directory_entry& entry : fs::directory_iterator(spill_root, ec)) {
    if (ec) break;
    std::error_code item_ec;
    if (!entry.is_directory(item_ec)) continue;
    const std::string name = entry.path().filename().string();
    if (!name.starts_with("run_")) continue;
    const std::size_t sep = name.find('_', 4);
    if (sep == std::string::npos || sep == 4) continue;
    std::uint64_t pid = 0;
    const char* begin = name.data() + 4;
    const char* end = name.data() + sep;
    const auto [stop, err] = std::from_chars(begin, end, pid);
    if (err != std::errc{} || stop != end) continue;
    if (!os::is_process_alive(pid)) fs::remove_all(entry.path(), item_ec);
  }
}

}
