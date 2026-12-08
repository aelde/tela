#include "check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/spill_file.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = h3::os;

std::vector<std::byte> make_pattern(std::size_t bytes, std::uint32_t seed) {
  std::vector<std::byte> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::byte>((i * 131u + seed * 17u + (i >> 8)) & 0xffu);
  }
  return out;
}

void test_alignment_and_lifecycle() {
  const fs::path root = check::scratch("spill_lifecycle_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  fs::path session_dir;
  {
    auto session = std::make_shared<h3::SpillSession>(root, 4096);
    session_dir = session->dir();
    require(fs::is_directory(session_dir), "session dir created");

    const std::vector<std::byte> payload = make_pattern(13579, 7);
    const h3::SpillRange r = session->write_host("blk_0", payload.data(), payload.size());
    require(r.file != nullptr, "write_host returns MappedFile");
    require(r.file_offset % h3::SpillSession::k_align_bytes == 0, "file_offset 4096B aligned");
    require(r.file->size() % h3::SpillSession::k_align_bytes == 0, "spill file size 4096B aligned");
    require(r.bytes == payload.size(), "logical byte size preserved");
    require(std::memcmp(r.file->data() + r.file_offset, payload.data(), payload.size()) == 0, "payload bytes match");
    require(session->bytes_written() == payload.size(), "bytes_written tracks logical bytes");

    std::vector<std::byte> direct_out(payload.size());
    h3::PinnedUploader loader("spill_read_test", std::size_t(1) << 20, 2);
    loader.read_host(direct_out.data(), {r.file->data() + r.file_offset, r.bytes, r.file.get(), r.file_offset});
    require(std::memcmp(direct_out.data(), payload.data(), payload.size()) == 0, "PinnedUploader read_host matches");
  }
  require(!fs::exists(session_dir), "normal teardown removes session dir and files");

  fs::path unwind_dir;
  bool caught = false;
  try {
    h3::SpillSession session(root);
    unwind_dir = session.dir();
    const std::vector<std::byte> payload = make_pattern(8192, 19);
    const h3::SpillRange r = session.write_host("unwind", payload.data(), payload.size());
    require(r.file != nullptr, "unwind spill created");
    throw std::runtime_error("simulated unwind");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "exception propagated");
  require(!fs::exists(unwind_dir), "exception unwind removes session dir");

  fs::remove_all(root, ec);
}

void test_heap_borrow_close_before_unlink_and_decommit() {
  const fs::path root = check::scratch("spill_heap_borrow_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  constexpr std::size_t k_span = std::size_t(2) << 20;
  fs::path session_dir;
  {
    h3::Heap heap;
    auto session = std::make_shared<h3::SpillSession>(root);
    session_dir = session->dir();
    heap.set_spill_session(session);
    session.reset();

    heap.reserve_host(2 * k_span);
    const std::vector<std::byte> a = make_pattern(k_span, 11);
    const std::vector<std::byte> b = make_pattern(k_span, 23);
    const h3::SpillRange ra = heap.spill_session()->write_host("span_a", a.data(), a.size());
    const h3::SpillRange rb = heap.spill_session()->write_host("span_b", b.data(), b.size());

    heap.borrow_range(k_span, k_span, rb.file, rb.file_offset);
    heap.borrow_range(0, k_span, ra.file, ra.file_offset);
    require(heap.borrowed_bytes() == 2 * k_span, "borrowed_bytes equals sum of sorted spans");
    require(!check::error_of([&] { heap.borrow_range(k_span / 2, 4096, ra.file, 0); }).empty(),
            "overlapping borrow_range throws");
    require(!check::error_of([&] { heap.borrow_range(2 * k_span, 4096, ra.file, 0); }).empty(),
            "out-of-bounds borrow_range throws");
    require(heap.borrowed_bytes() == 2 * k_span, "failed borrow_range preserves borrowed_");
  }
  require(!fs::exists(session_dir), "Heap destruction closed MappedFiles before SpillSession unlinked");
  fs::remove_all(root, ec);
}

void test_failfast_and_stale_sweep() {
  const fs::path root = check::scratch("spill_sweep_root");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);

  require(!check::error_of([&] {
    h3::SpillSession bad(root, std::numeric_limits<std::size_t>::max());
  }).empty(), "insufficient free space fails fast");

  const fs::path file_as_dir = check::scratch("spill_file_not_dir");
  {
    std::FILE* fp = os::open_file_write(file_as_dir);
    require(fp != nullptr, "create blocker file");
    std::fclose(fp);
  }
  require(!check::error_of([&] { h3::SpillSession bad(file_as_dir); }).empty(), "unwritable spill_root fails fast");
  fs::remove(file_as_dir, ec);

  const fs::path dead_dir = root / "run_999999999_stale";
  const fs::path live_dir = root / ("run_" + std::to_string(os::process_id()) + "_live");
  fs::create_directories(dead_dir, ec);
  fs::create_directories(live_dir, ec);
  {
    std::FILE* fp = os::open_file_write(dead_dir / "0_old.spill");
    require(fp != nullptr, "write stale marker");
    std::fclose(fp);
  }

  h3::SpillSession::sweep_stale(root);
  require(!fs::exists(dead_dir), "sweep_stale removes dead PID dir");
  require(fs::exists(live_dir), "sweep_stale spares live self PID dir");

  fs::remove_all(root, ec);
}

void test_host_ram_budget_and_prefers_tail() {
  const std::size_t prev = os::host_ram_budget_bytes();
  struct RestoreGuard {
    std::size_t v;
    ~RestoreGuard() noexcept { os::set_host_ram_budget_bytes(v); }
  } guard{prev};

  os::set_host_ram_budget_bytes(std::size_t(16) << 30);
  require(os::host_ram_budget_bytes() == (std::size_t(16) << 30), "set_host_ram_budget_bytes updates getter");
  require(os::host_mem_info().total_bytes == (std::size_t(16) << 30), "host_mem_info honors budget");
  require(os::MappedFile::prefers_file_backed_tail(), "prefers_file_backed_tail true under 16 GiB cap");

  os::set_host_ram_budget_bytes(0);
  const os::HostMemInfo real_mem = os::host_mem_info();
  require(os::MappedFile::prefers_file_backed_tail(real_mem.total_bytes),
          "prefers_file_backed_tail(need_bytes) true when need exceeds available headroom");
}

}

int main() {
  return check::run("spill_file_lifecycle_and_stale_sweep", [] {
    test_alignment_and_lifecycle();
    test_heap_borrow_close_before_unlink_and_decommit();
    test_failfast_and_stale_sweep();
    test_host_ram_budget_and_prefers_tail();
  });
}
