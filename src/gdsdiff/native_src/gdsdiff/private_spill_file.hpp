#pragma once

#include <cstdio>
#include <cstdlib>

#ifdef __linux__
#include <climits>
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

namespace gdsdiff {
#ifdef __linux__
inline bool disk_spill(int fd) {
    struct statfs info{};
    if (::fstatfs(fd, &info) != 0) return false;
    switch (static_cast<unsigned>(info.f_type)) {
        case TMPFS_MAGIC:
        case RAMFS_MAGIC:
        case HUGETLBFS_MAGIC: return false;
        default: return true;
    }
}

inline FILE* disk_spill_in(const char* directory) {
    if (!directory || !*directory) return nullptr;
    char path[PATH_MAX];
    const int size = std::snprintf(path, sizeof(path), "%s/.gdsdiff-spill-XXXXXX", directory);
    if (size < 0 || size >= int(sizeof(path))) return nullptr;
    const int fd = ::mkostemp(path, O_CLOEXEC);
    if (fd < 0) return nullptr;
    if (::unlink(path) == 0 && disk_spill(fd)) {
        if (auto* file = ::fdopen(fd, "w+b")) return file;
    }
    ::close(fd);
    return nullptr;
}
#endif

inline FILE* private_spill_file() {
#ifdef __linux__
    if (auto* preferred = disk_spill_in(std::getenv("TMPDIR"))) return preferred;
    if (auto* file = std::tmpfile()) {
        if (disk_spill(::fileno(file))) return file;
        std::fclose(file);
    }
    return disk_spill_in("/var/tmp");
#else
    return std::tmpfile();
#endif
}
}  // namespace gdsdiff
