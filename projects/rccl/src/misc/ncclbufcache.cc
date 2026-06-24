/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Process-global device-buffer reuse cache (ROCm / legacy hipExtMallocWithFlags path).
//
// Why: on ROCm 7.2 / gfx950, hipFree() of buffers obtained via
// hipExtMallocWithFlags() does NOT return physical pages to the driver. RCCL
// frees every per-comm transport/channel buffer correctly on comm-destroy
// (allocTracker -> 0), yet `hipMemGetInfo` "used" keeps climbing because the
// pages are stranded in the ROCm allocator. The miles RL colocate workload
// destroys+recreates the SAME communicators (identical ranks / buffSizes /
// channel count) every offload cycle, so the freed buffers are immediately
// re-allocated at IDENTICAL sizes next cycle -> pure churn of identical-shaped
// allocations -> unbounded "used" growth -> OOM.
//
// This cache sidesteps the allocator: on free we RETAIN the buffer in a
// process-global pool keyed by (size, device, flags); on the next alloc of the
// same (size, device, flags) we hand the retained buffer back instead of
// calling hipExtMallocWithFlags. The pool is bounded (NCCL_REUSE_DEVBUF_MAX),
// so churn stops growing. An atexit hook drains the pool with real hipFree.
//
// IMPORTANT: this is the legacy hipExtMallocWithFlags + hipIpcGetMemHandle
// path ONLY. It is gated by !ncclCuMemEnable() at every call site, so the
// CUDA/cuMem path is byte-for-byte unchanged.

#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct BufKey {
  size_t size;
  int dev;
  unsigned flags;
  bool operator==(const BufKey& o) const {
    return size == o.size && dev == o.dev && flags == o.flags;
  }
};
struct BufKeyHash {
  size_t operator()(const BufKey& k) const {
    size_t h = std::hash<size_t>()(k.size);
    h ^= std::hash<int>()(k.dev) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<unsigned>()(k.flags) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

std::mutex g_mtx;
// (size,dev,flags) -> stack of retained buffers ready for reuse.
std::unordered_map<BufKey, std::vector<void*>, BufKeyHash> g_free;
// ptr -> its (size,dev,flags): records the flags (not recoverable at free time)
// and lets us recognize buffers we own. Only buffers allocated through this
// cache are ever retained.
std::unordered_map<void*, BufKey> g_meta;
size_t g_retainedBytes = 0;

bool g_initDone = false;
bool g_enabled = true;          // master switch (NCCL_REUSE_DEVBUF, default on)
size_t g_capBytes = 0;          // NCCL_REUSE_DEVBUF_MAX, default 16 GiB
uint64_t g_dbgEvery = 0;        // NCCL_REUSE_DEVBUF_DEBUG: dump stats every N puts (0=off)

// --- diagnostic counters (atomic; printed at drain) ---
std::atomic<uint64_t> g_record{0};
std::atomic<uint64_t> g_recordSkip{0};      // record called with bad args / disabled
std::atomic<uint64_t> g_takeHit{0};
std::atomic<uint64_t> g_takeMiss{0};
std::atomic<uint64_t> g_putCached{0};
std::atomic<uint64_t> g_putNotOurs{0};      // ptr not in g_meta
std::atomic<uint64_t> g_putSizeMismatch{0}; // recorded size != free-time size
std::atomic<uint64_t> g_putOverCap{0};

void cacheStatsDump(const char* whence) {
  fprintf(stderr,
    "[ncclBufCache:%s] record=%llu recSkip=%llu | takeHit=%llu takeMiss=%llu | "
    "putCached=%llu putNotOurs=%llu putSizeMismatch=%llu putOverCap=%llu | "
    "retainedBytes=%zu cap=%zu metaEntries=%zu\n",
    whence,
    (unsigned long long)g_record.load(), (unsigned long long)g_recordSkip.load(),
    (unsigned long long)g_takeHit.load(), (unsigned long long)g_takeMiss.load(),
    (unsigned long long)g_putCached.load(), (unsigned long long)g_putNotOurs.load(),
    (unsigned long long)g_putSizeMismatch.load(), (unsigned long long)g_putOverCap.load(),
    g_retainedBytes, g_capBytes, g_meta.size());
}

void cacheDrainLocked() {
  for (auto& kv : g_free) {
    for (void* p : kv.second) {
      (void)hipFree(p);
      g_meta.erase(p);
    }
    kv.second.clear();
  }
  g_retainedBytes = 0;
}

void cacheAtExit() {
  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_dbgEvery) cacheStatsDump("atexit");  // only when NCCL_REUSE_DEVBUF_DEBUG set
  cacheDrainLocked();
}

void ensureInitLocked() {
  if (g_initDone) return;
  g_initDone = true;
  const char* en = getenv("NCCL_REUSE_DEVBUF");
  if (en && (en[0] == 0 && en[1] == 0)) g_enabled = false;
  const char* cap = getenv("NCCL_REUSE_DEVBUF_MAX");
  if (cap && cap[0]) {
    char* end = nullptr;
    unsigned long long v = strtoull(cap, &end, 10);
    g_capBytes = (size_t)v;            // bytes
  } else {
    g_capBytes = (size_t)16ull * 1024 * 1024 * 1024;  // default 16 GiB
  }
  const char* dbg = getenv("NCCL_REUSE_DEVBUF_DEBUG");
  if (dbg && dbg[0]) g_dbgEvery = strtoull(dbg, nullptr, 10);
  atexit(cacheAtExit);
}

} // namespace

extern "C" {

// Try to satisfy an allocation of (size,dev,flags) from the retained pool.
// Returns true and sets *ptr on a hit (no driver allocation performed).
bool ncclBufCacheTake(void** ptr, size_t size, int dev, unsigned flags) {
  if (size == 0) return false;
  std::lock_guard<std::mutex> lk(g_mtx);
  ensureInitLocked();
  if (!g_enabled) return false;
  BufKey k{size, dev, flags};
  auto it = g_free.find(k);
  if (it == g_free.end() || it->second.empty()) { g_takeMiss++; return false; }
  void* p = it->second.back();
  it->second.pop_back();
  g_retainedBytes -= size;
  *ptr = p;
  g_takeHit++;
  return true;
}

// Record a freshly-allocated buffer so we can recover its flags + canonical
// size at free time and recognize it as ours. Called right after a successful
// hipExtMallocWithFlags in the alloc wrappers. The recorded size is the
// REQUESTED size (nelem*sizeof(T)) and is treated as authoritative for keying.
void ncclBufCacheRecord(void* ptr, size_t size, int dev, unsigned flags) {
  if (ptr == nullptr || size == 0) { g_recordSkip++; return; }
  std::lock_guard<std::mutex> lk(g_mtx);
  ensureInitLocked();
  if (!g_enabled) { g_recordSkip++; return; }
  g_meta[ptr] = BufKey{size, dev, flags};
  g_record++;
}

// Return a buffer to the pool instead of hipFree. Returns true if retained
// (caller must NOT hipFree). Returns false if not ours or pool is full
// (caller falls back to real hipFree).
//
// IMPORTANT: the (size,dev,flags) key is taken from the RECORDED entry
// (g_meta), which is the authoritative requested-size from alloc time. The
// `freeSize` argument (from cuMemGetAddressRange at free) is only an advisory
// cross-check and is NOT used for keying -- the driver-reported size or its
// representation can differ from the requested size, which previously caused
// every Put to fall through (0 reuse).
bool ncclBufCachePut(void* ptr, size_t freeSize, int dev) {
  if (ptr == nullptr) return false;
  std::lock_guard<std::mutex> lk(g_mtx);
  ensureInitLocked();
  if (!g_enabled) return false;
  auto m = g_meta.find(ptr);
  if (m == g_meta.end()) { g_putNotOurs++; return false; }   // not allocated through this cache
  BufKey k = m->second;                                      // authoritative key from alloc time
  if (freeSize != 0 && freeSize != k.size) g_putSizeMismatch++;  // advisory only; do NOT reject
  if (g_retainedBytes + k.size > g_capBytes) {
    g_putOverCap++;
    g_meta.erase(m);
    return false;                                            // over budget: caller really frees
  }
  g_free[k].push_back(ptr);
  g_retainedBytes += k.size;
  g_putCached++;
  if (g_dbgEvery && (g_putCached.load() % g_dbgEvery) == 0) cacheStatsDump("periodic");
  return true;
}

} // extern "C"
