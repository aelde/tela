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

struct RamBudgetGuard {
  std::string prev_mb;
  std::string prev_tela;
  bool had_mb = false;
  bool had_tela = false;
  RamBudgetGuard() {
    prev_mb = os::env_var("H3_HOST_RAM_MB");
    prev_tela = os::env_var("TELA_RAM_BUDGET");
    had_mb = !prev_mb.empty();
    had_tela = !prev_tela.empty();
  }
  ~RamBudgetGuard() noexcept {
    os::clear_host_ram_budget_bytes();
    if (had_mb) os::set_env("H3_HOST_RAM_MB", prev_mb.c_str());
    else os::unset_env("H3_HOST_RAM_MB");
    if (had_tela) os::set_env("TELA_RAM_BUDGET", prev_tela.c_str());
    else os::unset_env("TELA_RAM_BUDGET");
  }
};

std::vector<std::byte> make_pattern(std::size_t bytes, std::uint32_t seed) {
  std::vector<std::byte> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::byte>((i * 131u + seed * 17u + (i >> 8)) & 0xffu);
  }
  return out;
}

std::size_t count_open_fds() {
  std::error_code ec;
  if (!fs::is_directory("/proc/self/fd", ec)) return 0;
  std::size_t n = 0;
  for (const auto& entry : fs::directory_iterator("/proc/self/fd", ec)) {
    (void)entry;
    ++n;
  }
  return n;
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
    const h3::SpillRange r = session->write_host(payload.data(), payload.size());
    require(r.file != nullptr, "write_host returns MappedFile");
    require(r.file_offset % h3::SpillSession::k_align_bytes == 0, "file_offset 4096B aligned");
    require(r.file->size() % h3::SpillSession::k_align_bytes == 0, "spill file size 4096B aligned");
    require(r.bytes == payload.size(), "logical byte size preserved");
    require(std::memcmp(r.file->data() + r.file_offset, payload.data(), payload.size()) == 0, "payload bytes match");
    require(session->written_bytes() == payload.size(), "written_bytes tracks logical bytes");

    std::vector<std::byte> direct_out(payload.size());
    h3::PinnedUploader loader("spill_read_test", std::size_t(1) << 20, 2);
    loader.read_host(direct_out.data(), r.source());
    require(std::memcmp(direct_out.data(), payload.data(), payload.size()) == 0, "PinnedUploader read_host matches");
  }
  require(!fs::exists(session_dir), "normal teardown removes session dir and files");

  fs::path unwind_dir;
  bool caught = false;
  try {
    h3::SpillSession session(root);
    unwind_dir = session.dir();
    const std::vector<std::byte> payload = make_pattern(8192, 19);
    const h3::SpillRange r = session.write_host(payload.data(), payload.size());
    require(r.file != nullptr, "unwind spill created");
    throw std::runtime_error("simulated unwind");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "exception propagated");
  require(!fs::exists(unwind_dir), "exception unwind removes session dir");

  fs::remove_all(root, ec);
}

void test_o_direct_bypasses_page_cache() {
  RamBudgetGuard guard;
  os::set_host_ram_budget_bytes(std::size_t(16) << 30);

  const fs::path root = check::disk_scratch("spill_odirect_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  {
    h3::SpillSession session(root, std::size_t(4) << 20);
    const std::vector<std::byte> payload = make_pattern(std::size_t(2) << 20, 41);
    const h3::SpillRange r = session.write_host(payload.data(), payload.size());
    require(r.file != nullptr, "direct write_host returns MappedFile");
    const bool cached_after_write = r.file->is_cached(r.file_offset, r.bytes);

    std::vector<std::byte> out(payload.size());
    h3::PinnedUploader loader("spill_odirect_read", std::size_t(1) << 20, 2);
    loader.read_host(out.data(), r.source());
    require(std::memcmp(out.data(), payload.data(), payload.size()) == 0, "O_DIRECT read matches payload");
    if (r.file->direct_align_bytes() > 0) {
      require(!cached_after_write, "O_DIRECT write leaves page cache cold");
      require(!r.file->is_cached(r.file_offset, r.bytes), "O_DIRECT read_host leaves page cache cold");
    }
  }
  fs::remove_all(root, ec);
}

void test_decommit_and_close_before_unlink() {
  const fs::path root = check::scratch("spill_heap_borrow_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  constexpr std::size_t k_span = std::size_t(2) << 20;
  fs::path session_dir;
  std::weak_ptr<const os::MappedFile> wp_a;
  std::weak_ptr<const os::MappedFile> wp_b;
  {
    auto session = std::make_shared<h3::SpillSession>(root);
    session_dir = session->dir();

    auto shadow = h3::Pinned::reserved(2 * k_span);
    shadow->commit(0, 2 * k_span);
    std::memset(shadow->data(), 0x5a, 2 * k_span);
    const os::HostRangeResidency before = os::host_range_residency(shadow->data(), 2 * k_span);
    require(before.resident_bytes > 0, "touched shadow buffer is resident before decommit");
    shadow->decommit(0, 2 * k_span);
    const os::HostRangeResidency after = os::host_range_residency(shadow->data(), 2 * k_span);
    require(after.resident_bytes < before.resident_bytes, "decommit releases shadow host pages");

    h3::Heap heap;
    heap.set_spill_session(session);
    heap.reserve_host(2 * k_span);

    const std::vector<std::byte> a = make_pattern(k_span, 11);
    const std::vector<std::byte> b = make_pattern(k_span, 23);
    h3::SpillRange ra = session->write_host(a.data(), a.size());
    h3::SpillRange rb = session->write_host(b.data(), b.size());
    wp_a = ra.file;
    wp_b = rb.file;

    heap.borrow_range(k_span, k_span, rb.file, rb.file_offset);
    heap.borrow_range(0, k_span, ra.file, ra.file_offset);
    const long refs_while_borrowed = ra.file.use_count();

    require(heap.borrowed_bytes() == 2 * k_span, "borrowed_bytes equals sum of sorted spans");
    require(!check::error_of([&] { heap.borrow_range(k_span / 2, 4096, ra.file, 0); }).empty(),
            "overlapping borrow_range throws");
    require(!check::error_of([&] { heap.borrow_range(2 * k_span, 4096, ra.file, 0); }).empty(),
            "out-of-bounds borrow_range throws");
    require(heap.borrowed_bytes() == 2 * k_span, "failed borrow_range preserves borrowed_");

    heap.reset();
    require(heap.borrowed_bytes() == 0, "reset clears borrowed spans");
    require(heap.spill_session() == nullptr, "reset releases heap spill session");
    require(ra.file.use_count() < refs_while_borrowed, "reset drops Heap MappedFile ref while session alive");
    ra = {};
    rb = {};
    require(!wp_a.expired() && !wp_b.expired(), "session still owns shard mappings before teardown");
    session.reset();
  }
  require(wp_a.expired() && wp_b.expired(), "MappedFiles expired before SpillSession unlinked");
  require(!fs::exists(session_dir), "Heap destruction closed MappedFiles before SpillSession unlinked");
  fs::remove_all(root, ec);
}

void test_mid_write_failure_and_boundaries() {
  const fs::path root = check::scratch("spill_bounds_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  h3::SpillSession session(root);
  const std::vector<std::byte> payload = make_pattern(4096, 3);
  const h3::SpillRange zhost = session.write_host(payload.data(), 0);
  require(zhost.file == nullptr && zhost.bytes == 0, "write_host zero bytes returns empty range");
  require(!check::error_of([&] { (void)session.write_host(nullptr, 4096); }).empty(),
          "write_host null ptr throws");
  require(!check::error_of([&] {
            (void)session.write_host(payload.data(), std::numeric_limits<std::size_t>::max());
          }).empty(),
          "write_host SIZE_MAX overflows checked_align_up");
  h3::PinnedUploader dummy_up("bounds", std::size_t(1) << 20, 1);
  const h3::SpillRange zdev = session.write_device(payload.data(), 0, nullptr, dummy_up);
  require(zdev.file == nullptr && zdev.bytes == 0, "write_device zero bytes returns empty range");
  require(!check::error_of([&] { (void)session.write_device(nullptr, 4096, nullptr, dummy_up); }).empty(),
          "write_device null ptr throws");

  const h3::SpillRange ok = session.write_host(payload.data(), payload.size());
  require(ok.file != nullptr, "valid write_host succeeds before close");

  h3::Heap heap;
  heap.reserve_host(8192);
  require(!check::error_of([&] { heap.borrow_range(0, 0, ok.file, 0); }).empty(), "borrow zero throws");
  require(!check::error_of([&] { heap.borrow_range(0, 4096, nullptr, 0); }).empty(), "borrow null file throws");
  require(!check::error_of([&] { heap.borrow_range(0, 4096, ok.file, ok.file->size()); }).empty(),
          "borrow past file EOF throws");
  require(heap.borrowed_bytes() == 0, "rejected borrow_range leaves borrowed_ empty");

  session.unlink_all();
  require(!check::error_of([&] { (void)session.write_host(payload.data(), payload.size()); }).empty(),
          "write_host on closed session throws");
  fs::remove_all(root, ec);
}

void test_spill_fd_budget_bound() {
  const fs::path root = check::scratch("spill_fd_bound_root");
  std::error_code ec;
  fs::remove_all(root, ec);

  const std::size_t fds_before = count_open_fds();
  constexpr std::size_t k_spans = 600;
  constexpr std::size_t k_span_bytes = 16384;
  {
    h3::SpillSession session(root);
    std::vector<h3::SpillRange> ranges;
    ranges.reserve(k_spans);
    for (std::size_t i = 0; i < k_spans; ++i) {
      const std::vector<std::byte> pat = make_pattern(k_span_bytes, static_cast<std::uint32_t>(i + 1));
      ranges.push_back(session.write_host(pat.data(), pat.size()));
    }
    require(session.written_bytes() == k_spans * k_span_bytes, "written_bytes sums all 600 spans");
    const std::size_t fds_during = count_open_fds();
    if (fds_before > 0) {
      require(fds_during <= fds_before + 16, "sharded spill session keeps open FD delta <= 16 across 600 spans");
    }
    for (std::size_t idx : {std::size_t(0), std::size_t(299), std::size_t(599)}) {
      const std::vector<std::byte> want = make_pattern(k_span_bytes, static_cast<std::uint32_t>(idx + 1));
      require(std::memcmp(ranges[idx].file->data() + ranges[idx].file_offset, want.data(), want.size()) == 0,
              "spot-checked sharded span matches");
    }
  }
  fs::remove_all(root, ec);
}

void test_failfast_and_stale_sweep() {
  const fs::path root = check::scratch("spill_sweep_root");
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);

  const std::string space_err = check::error_of([&] {
    h3::SpillSession bad(root, std::numeric_limits<std::size_t>::max());
  });
  require(space_err.find("--spill-dir") != std::string::npos, "insufficient free space names --spill-dir");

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

void test_ram_budget_tri_state_and_tela_env() {
  RamBudgetGuard guard;
  os::unset_env("H3_HOST_RAM_MB");
  os::unset_env("TELA_RAM_BUDGET");
  os::clear_host_ram_budget_bytes();
  const os::HostMemInfo real_mem = os::host_mem_info();
  require(real_mem.total_bytes > 0, "real host_mem_info total > 0");

  os::set_env("TELA_RAM_BUDGET", "8gb");
  require(os::host_ram_env_bytes() == (std::size_t(8) << 30), "TELA_RAM_BUDGET parsed by host_ram_env_bytes");
  require(os::host_mem_info().total_bytes <= (std::size_t(8) << 30), "TELA_RAM_BUDGET caps host_mem_info");
  require(os::prefers_nvme_spill(), "TELA_RAM_BUDGET=8gb enables prefers_nvme_spill");

  os::set_env("H3_HOST_RAM_MB", "4096");
  os::set_env("TELA_RAM_BUDGET", "auto");
  require(os::host_ram_env_bytes() == 0, "TELA_RAM_BUDGET=auto overrides H3_HOST_RAM_MB");
  os::unset_env("TELA_RAM_BUDGET");

  os::set_env("H3_HOST_RAM_MB", "8192");
  require(os::host_mem_info().total_bytes <= (std::size_t(8) << 30), "env H3_HOST_RAM_MB caps host_mem_info");
  require(os::prefers_nvme_spill(), "8 GiB env cap enables prefers_nvme_spill");

  os::set_host_ram_budget_bytes(0);
  require(os::host_mem_info().total_bytes == real_mem.total_bytes,
          "explicit --ram-budget auto (0) overrides H3_HOST_RAM_MB env");

  if (real_mem.total_bytes > (std::size_t(24) << 30)) {
    os::set_host_ram_budget_bytes(std::size_t(64) << 30);
    require(!os::prefers_nvme_spill(0), "64 GiB ram-budget does not force prefers_nvme_spill");
  }

  os::set_host_ram_budget_bytes(std::size_t(16) << 30);
  require(os::host_ram_budget_bytes() == (std::size_t(16) << 30), "set_host_ram_budget_bytes updates getter");
  require(os::host_mem_info().total_bytes <= (std::size_t(16) << 30), "host_mem_info honors 16 GiB cap");
  require(os::prefers_nvme_spill(), "prefers_nvme_spill true under 16 GiB cap");
  require(os::MappedFile::prefers_file_backed_tail(), "prefers_file_backed_tail true under 16 GiB cap");

  os::unset_env("H3_HOST_RAM_MB");
  require(os::host_ram_env_bytes() == 0, "host_ram_env_bytes never reads runtime g_host_ram_budget_bytes");

  os::set_env("H3_HOST_RAM_MB", "8192");
  os::clear_host_ram_budget_bytes();
  require(os::host_mem_info().total_bytes <= (std::size_t(8) << 30),
          "clear_host_ram_budget_bytes restores H3_HOST_RAM_MB fallback");

  os::unset_env("H3_HOST_RAM_MB");
  require(os::prefers_nvme_spill(real_mem.total_bytes),
          "prefers_nvme_spill(need_bytes) true when need exceeds available headroom");
}

}

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--sweep-dir") == 0) {
    h3::SpillSession::sweep_stale(fs::path(argv[2]));
    return 0;
  }
  return check::run("spill_file_lifecycle_and_stale_sweep", [] {
    test_alignment_and_lifecycle();
    test_o_direct_bypasses_page_cache();
    test_decommit_and_close_before_unlink();
    test_mid_write_failure_and_boundaries();
    test_spill_fd_budget_bound();
    test_failfast_and_stale_sweep();
    test_ram_budget_tri_state_and_tela_env();
  });
}
