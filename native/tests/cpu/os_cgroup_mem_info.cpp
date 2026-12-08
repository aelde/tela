#include "check.h"
#include "core/os.h"

#include <cstdlib>
#include <string>

namespace {

using check::require;
namespace os = h3::os;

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
      require(os::MappedFile::prefers_file_backed_tail(), "prefers_file_backed_tail enabled under tight cgroup");
    }
  }
}

}

int main() {
  return check::run("os_cgroup_mem_info", [] { test_cgroup_mem_info(); });
}
