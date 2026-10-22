// ToolGrammar: device memory reuse for the MiniTorch CUDA ops.
//
// hw4's kernels call cudaMalloc / cudaMemcpy / cudaFree for every argument of
// every op (~9 allocations per matmul, ~270 ops per GPT-2 decode step), and
// re-upload weights each time. This header provides:
//
//  * poolMalloc / poolFree: a caching allocator. Freed blocks go to a free list
//    keyed by size and are reused for requests of the same or up to 2x smaller
//    size, so steady-state decoding makes no cudaMalloc/cudaFree calls.
//  * persistent buffers: registerPersistent(host, bytes) uploads a host array
//    once (e.g. model weights). uploadInput(&d, host, bytes) then returns the
//    resident device copy instead of copying again; poolFree ignores it.
//
// Each .so that includes this header has its own static pool (header-only).
// Persistent buffers assume the host array is not modified after registration
// (true for inference weights); call unregisterPersistent before changing it.
#pragma once

#include <cuda_runtime.h>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace tg_pool {

inline std::multimap<size_t, void*>& freeList() { static std::multimap<size_t, void*> m; return m; }
inline std::unordered_map<void*, size_t>& blockSize() { static std::unordered_map<void*, size_t> m; return m; }
inline std::unordered_map<const void*, std::pair<void*, size_t>>& persistent() {
  static std::unordered_map<const void*, std::pair<void*, size_t>> m; return m;
}
inline std::unordered_set<void*>& persistentDev() { static std::unordered_set<void*> s; return s; }

inline cudaError_t mallocRaw(void** p, size_t bytes) {
  if (bytes == 0) bytes = 1;
  auto& fl = freeList();
  auto it = fl.lower_bound(bytes);
  if (it != fl.end() && it->first <= 2 * bytes) {
    *p = it->second;
    fl.erase(it);
    return cudaSuccess;
  }
  cudaError_t err = cudaMalloc(p, bytes);
  if (err != cudaSuccess) {            // out of memory: release cached blocks and retry
    for (auto& kv : fl) { blockSize().erase(kv.second); cudaFree(kv.second); }
    fl.clear();
    err = cudaMalloc(p, bytes);
  }
  if (err == cudaSuccess) blockSize()[*p] = bytes;
  return err;
}

}  // namespace tg_pool

template <class T>
inline cudaError_t poolMalloc(T** p, size_t bytes) {
  return tg_pool::mallocRaw(reinterpret_cast<void**>(p), bytes);
}

inline cudaError_t poolFree(void* p) {
  if (p == nullptr || tg_pool::persistentDev().count(p)) return cudaSuccess;
  auto it = tg_pool::blockSize().find(p);
  if (it == tg_pool::blockSize().end()) return cudaFree(p);
  tg_pool::freeList().emplace(it->second, p);
  return cudaSuccess;
}

// Device pointer holding `bytes` of `host`: the resident copy if registered, else a
// pooled buffer filled with cudaMemcpy. Release with poolFree as usual.
template <class T>
inline cudaError_t uploadInput(T** d, const void* host, size_t bytes) {
  auto& pm = tg_pool::persistent();
  auto it = pm.find(host);
  if (it != pm.end() && it->second.second >= bytes) {
    *d = reinterpret_cast<T*>(it->second.first);
    return cudaSuccess;
  }
  cudaError_t err = poolMalloc(d, bytes);
  if (err != cudaSuccess) return err;
  return cudaMemcpy(*d, host, bytes, cudaMemcpyHostToDevice);
}

extern "C" {
// Upload `bytes` of `host` once and keep it on the device. Returns 0 on success.
inline int registerPersistentImpl(const void* host, size_t bytes) {
  auto& pm = tg_pool::persistent();
  if (pm.count(host)) return 0;
  void* d = nullptr;
  if (cudaMalloc(&d, bytes) != cudaSuccess) return 1;
  if (cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); return 1; }
  pm[host] = {d, bytes};
  tg_pool::persistentDev().insert(d);
  return 0;
}

inline void unregisterPersistentImpl(const void* host) {
  auto& pm = tg_pool::persistent();
  auto it = pm.find(host);
  if (it == pm.end()) return;
  tg_pool::persistentDev().erase(it->second.first);
  cudaFree(it->second.first);
  pm.erase(it);
}
}
