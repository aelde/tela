#include "check.h"
#include "core/os.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = h3::os;

void write_text(const fs::path& p, const std::string& content) {
  std::error_code ec;
  fs::create_directories(p.parent_path(), ec);
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open synthetic cgroup file");
  require(std::fwrite(content.data(), 1, content.size(), fp) == content.size(), "write synthetic cgroup file");
  std::fclose(fp);
}

void test_synthetic_cgroup_v2_parser() {
  constexpr std::size_t k_gib = std::size_t(1) << 30;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  const fs::path root = check::scratch("cgroup_v2_synth");
  std::error_code ec;
  fs::remove_all(root, ec);

  {
    const fs::path cg_root = root / "case_ancestor";
    const fs::path proc_cg = root / "proc_ancestor";
    write_text(proc_cg, "0::/parent/leaf\n");
    write_text(cg_root / "memory.max", std::to_string(16 * k_gib) + "\n");
    write_text(cg_root / "memory.current", std::to_string(1 * k_gib) + "\n");
    write_text(cg_root / "parent" / "memory.max", std::to_string(8 * k_gib) + "\n");
    write_text(cg_root / "parent" / "memory.current", std::to_string(2 * k_gib) + "\n");
    write_text(cg_root / "parent" / "memory.stat", "anon 1073741824\ninactive_file " + std::to_string(k_gib) + "\n");
    write_text(cg_root / "parent" / "leaf" / "memory.max", std::to_string(12 * k_gib) + "\n");
    write_text(cg_root / "parent" / "leaf" / "memory.current", std::to_string(2 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == 8 * k_gib, "tighter ancestor limit wins");
    require(cap.available == 7 * k_gib, "inactive_file added to available headroom");
  }

  {
    const fs::path cg_root = root / "case_inactive_clamp";
    const fs::path proc_cg = root / "proc_inactive_clamp";
    write_text(proc_cg, "0::/slice\n");
    write_text(cg_root / "slice" / "memory.max", std::to_string(4 * k_gib) + "\n");
    write_text(cg_root / "slice" / "memory.current", std::to_string(1 * k_gib) + "\n");
    write_text(cg_root / "slice" / "memory.stat", "inactive_file " + std::to_string(5 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == 4 * k_gib && cap.available == 4 * k_gib, "inactive_file clamped to limit");
  }

  {
    const fs::path cg_root = root / "case_over_max";
    const fs::path proc_cg = root / "proc_over_max";
    write_text(proc_cg, "0::/over\n");
    write_text(cg_root / "over" / "memory.max", std::to_string(4 * k_gib) + "\n");
    write_text(cg_root / "over" / "memory.current", std::to_string(5 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == 4 * k_gib && cap.available == 0, "current > max saturates available to 0");
  }

  {
    const fs::path cg_root = root / "case_unlimited";
    const fs::path proc_cg = root / "proc_unlimited";
    write_text(proc_cg, "0::/free\n");
    write_text(cg_root / "memory.max", "max\n");
    write_text(cg_root / "free" / "memory.max", "max\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == k_max && cap.available == k_max, "all max returns SIZE_MAX");
  }

  {
    const fs::path cg_root = root / "case_corrupt";
    const fs::path proc_cg = root / "proc_corrupt";
    write_text(proc_cg, "1:name=systemd:/foo\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == k_max && cap.available == k_max, "missing 0:: line returns SIZE_MAX");
  }

  fs::remove_all(root, ec);
}

void test_cgroup_mem_info() {
  const os::HostMemInfo info = os::host_mem_info();
  require(info.total_bytes > 0, "total_bytes > 0");
  require(info.available_bytes > 0 && info.available_bytes <= info.total_bytes, "0 < available_bytes <= total_bytes");
  require(info.commit_available_bytes > 0 && info.commit_available_bytes <= info.total_bytes,
          "0 < commit_available_bytes <= total_bytes");

  const std::string expect_str = os::env_var("TELA_EXPECT_MAX_RAM_BYTES");
  if (!expect_str.empty()) {
    const std::size_t expect_max = static_cast<std::size_t>(std::strtoull(expect_str.c_str(), nullptr, 10));
    require(expect_max > 0, "valid TELA_EXPECT_MAX_RAM_BYTES");
    require(info.total_bytes <= expect_max, "cgroup total_bytes clamped <= MemoryMax");
    require(info.available_bytes <= expect_max, "cgroup available_bytes clamped <= MemoryMax");
    require(info.commit_available_bytes <= expect_max, "cgroup commit_available_bytes clamped <= MemoryMax");
    if (expect_max <= (std::size_t(24) << 30)) {
      require(os::prefers_nvme_spill(), "prefers_nvme_spill enabled under tight cgroup");
      require(os::MappedFile::prefers_file_backed_tail(), "prefers_file_backed_tail enabled under tight cgroup");
    }
  }
}

}

int main() {
  return check::run("os_cgroup_mem_info", [] {
    test_synthetic_cgroup_v2_parser();
    test_cgroup_mem_info();
  });
}
