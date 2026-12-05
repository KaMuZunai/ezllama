// include/strata/kernels/cpu/numa.hpp - glados: just enough NUMA for a two-socket host (Linux; one node elsewhere).
//
// The expert arena is spread over the nodes one expert at a time (expert id modulo the node count), and the CPU's
// expert work is handed to the threads of the node that holds each expert, so every node's memory channels stream
// their own experts instead of one node serving both sockets over the interconnect (measured on 2x Xeon Gold 6154:
// 52 GB/s from one node, 94 GB/s from both; a remote read 24 GB/s).  STRATA_NUMA=0 turns it off.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::kernels::cpu::numa {

inline int nodes() {
#if defined(__linux__)
    static const int n = [] {
        int c = 0;
        for (int i = 0; i < 64; ++i) {
            char p[64];
            std::snprintf(p, sizeof p, "/sys/devices/system/node/node%d", i);
            if (access(p, F_OK) == 0) c = i + 1;
        }
        return c < 1 ? 1 : c;
    }();
    return n;
#else
    return 1;
#endif
}

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NUMA");
        return nodes() > 1 && nodes() <= 4 && !(v != nullptr && v[0] == '0');
    }();
    return on;
}

inline int node_of_cpu(int cpu) {
#if defined(__linux__)
    for (int i = 0; i < nodes(); ++i) {
        char p[96];
        std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/node%d", cpu, i);
        if (access(p, F_OK) == 0) return i;
    }
#endif
    (void) cpu;
    return 0;
}

/// The node of the page holding `p` (-1 when unknown).
inline int node_of_addr(const void* p) {
#if defined(__linux__)
    int node = -1;
    // MPOL_F_NODE | MPOL_F_ADDR
    if (syscall(SYS_get_mempolicy, &node, nullptr, 0ul, (void*) p, 3ul) == 0) return node;
#endif
    (void) p;
    return -1;
}

/// How the expert arena was placed: 0 = whole experts on node (expert id % nodes), n > 1 = every expert's gate, up
/// and down rows cut into n equal parts, part p on node p (each node then holds an equal share of every expert, so the
/// CPU's work of any layer splits evenly however the routing falls).  Set by the arena's owner.
inline std::atomic<int>& row_split() {
    static std::atomic<int> v{0};
    return v;
}

/// Prefer `node` for the pages of [addr, addr + len) not yet allocated (MPOL_PREFERRED: never fails an allocation).
inline bool prefer(void* addr, size_t len, int node) {
#if defined(__linux__)
    const uintptr_t pg = 4096, a = (uintptr_t) addr & ~(pg - 1), b = ((uintptr_t) addr + len + pg - 1) & ~(pg - 1);
    unsigned long mask = 1ul << node;
    return syscall(SYS_mbind, (void*) a, (unsigned long) (b - a), 1 /* MPOL_PREFERRED */, &mask, 64ul, 0u) == 0;
#else
    (void) addr; (void) len; (void) node;
    return false;
#endif
}

/// Bytes node `node` could hand an allocation: its free memory plus its page cache (clean file pages the kernel
/// evicts on demand), from sysfs; -1 when unknown.
inline long long node_room(int node) {
#if defined(__linux__)
    char path[96];
    std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", node);
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    long long free_kb = -1, file_kb = -1;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        int n = 0;
        long long v = 0;
        if (std::sscanf(line, "Node %d MemFree: %lld", &n, &v) == 2) free_kb = v;
        else if (std::sscanf(line, "Node %d FilePages: %lld", &n, &v) == 2) file_kb = v;
    }
    std::fclose(f);
    return free_kb < 0 || file_kb < 0 ? -1 : (free_kb + file_kb) * 1024;
#else
    (void) node;
    return -1;
#endif
}

/// Like prefer(), but MPOL_BIND when `strict`: the pages go to `node` even when it is full of page cache (the kernel
/// evicts cache there) - MPOL_PREFERRED then puts them on the other node instead, and its threads read them across
/// the sockets.  Only strict where node_room() shows the room, or an allocation could wake the OOM killer.
inline bool place(void* addr, size_t len, int node, bool strict) {
#if defined(__linux__)
    if (!strict) return prefer(addr, len, node);
    const uintptr_t pg = 4096, a = (uintptr_t) addr & ~(pg - 1), b = ((uintptr_t) addr + len + pg - 1) & ~(pg - 1);
    unsigned long mask = 1ul << node;
    return syscall(SYS_mbind, (void*) a, (unsigned long) (b - a), 2 /* MPOL_BIND */, &mask, 64ul, 0u) == 0;
#else
    (void) addr; (void) len; (void) node; (void) strict;
    return false;
#endif
}

}  // namespace strata::kernels::cpu::numa
