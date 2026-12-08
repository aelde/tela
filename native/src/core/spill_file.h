#pragma once

#include "core/os.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace h3 {

class PinnedUploader;

struct SpillRange {
  std::shared_ptr<const os::MappedFile> file;
  std::size_t file_offset = 0;
  std::size_t bytes = 0;
};

class SpillSession {
 public:
  static constexpr std::size_t k_align_bytes = 4096;
  static constexpr std::size_t k_chunk_bytes = std::size_t(64) << 20;

  explicit SpillSession(const std::filesystem::path& spill_root, std::size_t min_free_bytes = 0);
  ~SpillSession() noexcept;
  SpillSession(const SpillSession&) = delete;
  SpillSession& operator=(const SpillSession&) = delete;
  SpillSession(SpillSession&&) = delete;
  SpillSession& operator=(SpillSession&&) = delete;

  SpillRange write_host(std::string_view tag, const std::byte* data, std::size_t bytes);
  SpillRange write_device(std::string_view tag, const void* dev_ptr, std::size_t bytes,
                          cudaStream_t stream, PinnedUploader& bounce);

  void unlink_all() noexcept;
  static void sweep_stale(const std::filesystem::path& spill_root) noexcept;
  const std::filesystem::path& dir() const noexcept { return dir_; }
  std::size_t bytes_written() const noexcept { return bytes_written_.load(std::memory_order_acquire); }

 private:
  std::filesystem::path next_file_path(std::string_view tag);
  SpillRange finalize_file(const std::filesystem::path& path, std::size_t logical_bytes);

  mutable std::mutex mu_;
  std::filesystem::path dir_;
  std::vector<std::filesystem::path> files_;
  std::atomic<std::uint64_t> seq_{0};
  std::atomic<std::size_t> bytes_written_{0};
  bool closed_ = false;
};

}
