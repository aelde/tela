#include "test_gpu_utils.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/spill_file.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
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

void run_test() {
  test_gpu::VramScope scope;
  const fs::path spill_root = check::scratch("heap_fold_spill_l0");
  std::error_code ec;
  fs::remove_all(spill_root, ec);

  const std::size_t prev_budget = os::host_ram_budget_bytes();
  struct BudgetGuard {
    std::size_t v;
    ~BudgetGuard() noexcept { os::set_host_ram_budget_bytes(v); }
  } budget_guard{prev_budget};
  os::set_host_ram_budget_bytes(std::size_t(12) << 30);

  constexpr int k_blocks = 50;
  constexpr std::size_t k_block_bytes = std::size_t(4) << 20;
  constexpr std::size_t k_words = k_block_bytes / sizeof(std::uint32_t);
  fs::path session_dir;
  {
    h3::gpu::Stream stream = h3::gpu::Stream::create();
    auto session = std::make_shared<h3::SpillSession>(spill_root, std::size_t(k_blocks) * k_block_bytes);
    session_dir = session->dir();

    h3::Heap heap;
    heap.set_spill_session(session);
    heap.reserve(std::size_t(k_blocks + 4) * k_block_bytes);

    test_gpu::DeviceBuf<std::uint32_t> stage(k_words);
    std::vector<std::size_t> offsets(k_blocks);
    for (int i = 0; i < k_blocks; ++i) {
      heap.align_granularity();
      offsets[i] = heap.used();
      (void)heap.alloc_unmapped(k_block_bytes, 256);
      fill_block_pattern<<<static_cast<unsigned>((k_words + 255) / 256), 256, 0, stream>>>(
          stage.ptr, k_words, static_cast<std::uint32_t>(i * 1009 + 7));
      CUDA_CHECK(cudaGetLastError());
      heap.spill_device_range(offsets[i], k_block_bytes, stage.ptr, "blk_" + std::to_string(i), stream);
    }
    require(session->bytes_written() == std::size_t(k_blocks) * k_block_bytes, "all 50 blocks spilled");
    require(heap.borrowed_bytes() == std::size_t(k_blocks) * k_block_bytes, "all 50 blocks borrowed");

    heap.restore(stream);
    heap.park(stream);
    heap.restore(stream);

    std::vector<std::uint32_t> got(k_words);
    for (int i = 0; i < k_blocks; ++i) {
      const auto* dev_blk = reinterpret_cast<const std::uint32_t*>(heap.base_address() + offsets[i]);
      CUDA_CHECK(cudaMemcpyAsync(got.data(), dev_blk, k_block_bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const std::uint32_t seed = static_cast<std::uint32_t>(i * 1009 + 7);
      for (std::size_t w = 0; w < k_words; ++w) {
        if (got[w] != static_cast<std::uint32_t>(w * 2654435761u + seed)) {
          throw std::runtime_error("bit-exact mismatch in block " + std::to_string(i));
        }
      }
    }
    const std::size_t hwm = read_vm_hwm_bytes();
    if (hwm > 0) require(hwm <= (std::size_t(11) << 30) + (std::size_t(512) << 20), "VmHWM <= 11.5 GiB");
  }
  require(!fs::exists(session_dir), "0 leftover spill files after teardown");
  fs::remove_all(spill_root, ec);
  scope.check_clean("heap_fold_spill_under_cgroup");
}

}

int main() {
  return test_gpu::run("heap_fold_spill_under_cgroup", [] { run_test(); });
}
