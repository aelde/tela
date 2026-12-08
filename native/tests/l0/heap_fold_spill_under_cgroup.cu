#include "test_gpu_utils.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/spill_file.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = h3::os;

__global__ void fill_block_pattern(std::uint32_t* out, std::size_t words, std::uint32_t seed) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < words) out[i] = static_cast<std::uint32_t>(i * 2654435761u + seed);
}

std::size_t read_vm_hwm_bytes() {
  std::ifstream in("/proc/self/status");
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return static_cast<std::size_t>(std::strtoull(line.c_str() + 6, nullptr, 10)) * 1024ULL;
    }
  }
  return 0;
}

void verify_device_pattern(const void* dev_ptr, std::size_t bytes, std::uint32_t seed, cudaStream_t stream,
                           const char* label) {
  const std::size_t words = bytes / sizeof(std::uint32_t);
  std::vector<std::uint32_t> got(words);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (std::size_t w = 0; w < words; ++w) {
    if (got[w] != static_cast<std::uint32_t>(w * 2654435761u + seed)) {
      throw std::runtime_error(std::string("bit-exact mismatch in ") + label);
    }
  }
}

void test_large_multi_chunk_and_unborrowed_park(const fs::path& spill_root, h3::gpu::Stream& stream) {
  constexpr std::size_t k_big_bytes = std::size_t(80) << 20;
  constexpr std::size_t k_blk_bytes = std::size_t(64) << 20;
  constexpr int k_extra_blocks = 8;
  constexpr std::size_t k_unborrowed_bytes = std::size_t(16) << 20;
  constexpr std::size_t k_total_spilled = k_big_bytes + std::size_t(k_extra_blocks) * k_blk_bytes;

  const std::size_t hwm_before = read_vm_hwm_bytes();
  fs::path session_dir;
  {
    auto session = std::make_shared<h3::SpillSession>(spill_root, k_total_spilled + k_unborrowed_bytes);
    session_dir = session->dir();

    h3::Heap heap;
    heap.set_spill_session(session);
    heap.reserve(std::size_t(2) << 30);

    test_gpu::DeviceBuf<std::uint32_t> stage(k_big_bytes / sizeof(std::uint32_t));
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> sizes;
    std::vector<std::uint32_t> seeds;

    heap.align_granularity();
    const std::size_t big_off = heap.used();
    (void)heap.alloc_unmapped(k_big_bytes, 256);
    const std::size_t big_words = k_big_bytes / sizeof(std::uint32_t);
    fill_block_pattern<<<static_cast<unsigned>((big_words + 255) / 256), 256, 0, stream>>>(stage.ptr, big_words, 777u);
    CUDA_CHECK(cudaGetLastError());
    heap.spill_device_range(big_off, k_big_bytes, stage.ptr, "big_80m", stream);
    offsets.push_back(big_off);
    sizes.push_back(k_big_bytes);
    seeds.push_back(777u);

    for (int i = 0; i < k_extra_blocks; ++i) {
      heap.align_granularity();
      const std::size_t off = heap.used();
      (void)heap.alloc_unmapped(k_blk_bytes, 256);
      const std::size_t words = k_blk_bytes / sizeof(std::uint32_t);
      const std::uint32_t seed = static_cast<std::uint32_t>(i * 1009 + 13);
      fill_block_pattern<<<static_cast<unsigned>((words + 255) / 256), 256, 0, stream>>>(stage.ptr, words, seed);
      CUDA_CHECK(cudaGetLastError());
      heap.spill_device_range(off, k_blk_bytes, stage.ptr, "blk_" + std::to_string(i), stream);
      offsets.push_back(off);
      sizes.push_back(k_blk_bytes);
      seeds.push_back(seed);
    }
    require(session->written_bytes() == k_total_spilled, "written_bytes matches 592 MiB multi-chunk spill");
    require(heap.borrowed_bytes() == k_total_spilled, "borrowed_bytes matches 592 MiB multi-chunk spill");

    heap.restore(stream);
    heap.align_granularity();
    const std::size_t unborrowed_off = heap.used();
    void* unborrowed_ptr = heap.alloc(k_unborrowed_bytes, 256);
    const std::size_t unborrowed_words = k_unborrowed_bytes / sizeof(std::uint32_t);
    fill_block_pattern<<<static_cast<unsigned>((unborrowed_words + 255) / 256), 256, 0, stream>>>(
        static_cast<std::uint32_t*>(unborrowed_ptr), unborrowed_words, 4242u);
    CUDA_CHECK(cudaGetLastError());

    heap.park(stream);
    require(heap.mapped() == 0, "park unmaps all device chunks");
    require(heap.borrowed_bytes() >= k_total_spilled + k_unborrowed_bytes, "park spills unborrowed device range");

    heap.restore(stream);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + offsets[i]), sizes[i], seeds[i],
                            stream, "spilled_block");
    }
    verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + unborrowed_off), k_unborrowed_bytes,
                          4242u, stream, "unborrowed_parked_block");

    const std::size_t hwm_after = read_vm_hwm_bytes();
    if (hwm_before > 0 && hwm_after >= hwm_before) {
      require(hwm_after - hwm_before < (std::size_t(256) << 20), "delta VmHWM < 256 MiB while spilling 608 MiB");
      require(hwm_after <= (std::size_t(11) << 30) + (std::size_t(512) << 20), "VmHWM <= 11.5 GiB");
    }
  }
  require(!fs::exists(session_dir), "0 leftover spill files after multi-chunk teardown");
}

void test_mixed_partial_span_and_rollback(const fs::path& spill_root, h3::gpu::Stream& stream) {
  constexpr std::size_t k_part = std::size_t(4) << 20;
  constexpr std::size_t k_total = 3 * k_part;
  const std::size_t part_words = k_part / sizeof(std::uint32_t);

  auto session = std::make_shared<h3::SpillSession>(spill_root, k_total * 2);
  h3::Heap heap;
  heap.set_spill_session(session);
  heap.reserve(std::size_t(64) << 20);
  (void)heap.alloc_unmapped(k_total, 256);

  std::vector<std::uint32_t> mid_host(part_words);
  for (std::size_t w = 0; w < part_words; ++w) mid_host[w] = static_cast<std::uint32_t>(w * 2654435761u + 222u);
  const h3::SpillRange mid_range = session->write_host("mid", reinterpret_cast<const std::byte*>(mid_host.data()), k_part);
  heap.borrow_range(k_part, k_part, mid_range.file, mid_range.file_offset);

  test_gpu::DeviceBuf<std::uint32_t> stage(k_total / sizeof(std::uint32_t));
  fill_block_pattern<<<static_cast<unsigned>((part_words + 255) / 256), 256, 0, stream>>>(stage.ptr, part_words, 111u);
  fill_block_pattern<<<static_cast<unsigned>((part_words + 255) / 256), 256, 0, stream>>>(
      stage.ptr + part_words, part_words, 999u);
  fill_block_pattern<<<static_cast<unsigned>((part_words + 255) / 256), 256, 0, stream>>>(
      stage.ptr + 2 * part_words, part_words, 333u);
  CUDA_CHECK(cudaGetLastError());

  heap.spill_device_range(0, k_total, stage.ptr, "mixed", stream);
  require(heap.borrowed_bytes() == k_total, "mixed partial-span fills prefix and suffix");

  heap.restore(stream);
  verify_device_pattern(reinterpret_cast<const void*>(heap.base_address()), k_part, 111u, stream, "mixed_prefix");
  verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + k_part), k_part, 222u, stream,
                        "mixed_preserved_mid");
  verify_device_pattern(reinterpret_cast<const void*>(heap.base_address() + 2 * k_part), k_part, 333u, stream,
                        "mixed_suffix");

  heap.align_granularity();
  const std::size_t fail_off = heap.used();
  (void)heap.alloc_unmapped(k_part, 256);
  const std::size_t borrowed_before = heap.borrowed_bytes();
  session->unlink_all();
  require(!check::error_of([&] {
            heap.spill_device_range(fail_off, k_part, stage.ptr, "after_unlink", stream);
          }).empty(),
          "spill_device_range throws on closed session");
  require(heap.borrowed_bytes() == borrowed_before, "failed spill_device_range preserves borrowed_");
}

void test_unaligned_upload_streamed_both_modes(const fs::path& spill_root, h3::gpu::Stream& stream) {
  constexpr std::size_t k_file_bytes = std::size_t(1) << 20;
  std::vector<std::byte> payload(k_file_bytes);
  for (std::size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::byte>((i * 197u + (i >> 5) + 3u) & 0xffu);
  }

  h3::SpillSession session(spill_root, k_file_bytes * 2);
  const h3::SpillRange r = session.write_host("unaligned_src", payload.data(), payload.size());

  const std::string prev_pin = os::env_var("H3_HOST_PIN_LIMIT_MB");
  struct PinEnvGuard {
    std::string prev;
    ~PinEnvGuard() noexcept {
      if (prev.empty()) os::unset_env("H3_HOST_PIN_LIMIT_MB");
      else os::set_env("H3_HOST_PIN_LIMIT_MB", prev.c_str());
    }
  } pin_guard{prev_pin};

  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 1) os::set_env("H3_HOST_PIN_LIMIT_MB", "0");
    else os::unset_env("H3_HOST_PIN_LIMIT_MB");

    h3::PinnedUploader up("l0_unaligned", std::size_t(256) << 10, 2);
    for (std::size_t sub_off : {std::size_t(256), std::size_t(4608)}) {
      const std::size_t len = (std::size_t(300) << 10) + 128;
      test_gpu::DeviceBuf<std::byte> dst(len);
      const h3::Copy cp{r.file->data() + r.file_offset + sub_off, 0, len, r.file.get()};
      up.upload_streamed(dst.ptr, cp, stream);
      up.drain();
      CUDA_CHECK(cudaStreamSynchronize(stream));

      std::vector<std::byte> got(len);
      CUDA_CHECK(cudaMemcpy(got.data(), dst.ptr, len, cudaMemcpyDeviceToHost));
      require(std::memcmp(got.data(), payload.data() + sub_off, len) == 0,
              mode == 0 ? "unaligned upload_streamed pinned matches" : "unaligned upload_streamed bounce matches");
    }
    if (r.file->direct_align_bytes() > 0) {
      require(!r.file->is_cached(r.file_offset, r.bytes), "unaligned upload_streamed keeps page cache cold");
    }
  }
}

void run_test() {
  CUDA_CHECK(cudaFree(0));
  test_gpu::VramScope scope;

  const fs::path spill_root = check::scratch("heap_fold_spill_l0");
  std::error_code ec;
  fs::remove_all(spill_root, ec);

  struct BudgetGuard {
    ~BudgetGuard() noexcept { os::clear_host_ram_budget_bytes(); }
  } budget_guard;
  os::set_host_ram_budget_bytes(std::size_t(12) << 30);

  {
    h3::gpu::Stream stream = h3::gpu::Stream::create();
    test_large_multi_chunk_and_unborrowed_park(spill_root, stream);
    test_mixed_partial_span_and_rollback(spill_root, stream);
    test_unaligned_upload_streamed_both_modes(spill_root, stream);
  }

  fs::remove_all(spill_root, ec);
  scope.check_clean("heap_fold_spill_under_cgroup");
}

}

int main() {
  return test_gpu::run("heap_fold_spill_under_cgroup", [] { run_test(); });
}
