// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.

#include "cuda/dma_engine.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda/gpu_common.h"

namespace leveldb {
namespace gpu {
namespace {

constexpr unsigned long long kMix = 0x9E3779B97F4A7C15ull;

uint64_t NowMicros() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// Soft error check: the library reports, it does not abort.
#define DMA_TRY(expr)                                                      \
  do {                                                                     \
    cudaError_t dma_try_err_ = (expr);                                     \
    if (dma_try_err_ != cudaSuccess) {                                     \
      if (err != nullptr) {                                                \
        *err = std::string(#expr) + ": " + cudaGetErrorString(dma_try_err_); \
      }                                                                    \
      return false;                                                        \
    }                                                                      \
  } while (0)

__device__ __forceinline__ unsigned long long MixWord(unsigned long long w) {
  return w * kMix;
}

// XOR-reduction, so the result is independent of how work was split across
// blocks, streams and chunks.  Expects a multiple of 8 bytes.
__global__ void ChecksumKernel(const unsigned long long* __restrict__ p,
                               size_t n_words,
                               unsigned long long* __restrict__ out) {
  unsigned long long acc = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n_words; i += stride) {
    acc ^= MixWord(p[i]);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc ^= __shfl_down_sync(0xffffffffu, acc, off);
  }
  __shared__ unsigned long long warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = acc;
  __syncthreads();
  const int num_warps = (blockDim.x + 31) / 32;
  if (warp == 0) {
    acc = (lane < num_warps) ? warp_sums[lane] : 0ull;
    for (int off = 16; off > 0; off >>= 1) {
      acc ^= __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) atomicXor(out, acc);
  }
}

int ChecksumBlocks(size_t n_words) {
  size_t blocks = (n_words + 255) / 256;
  if (blocks == 0) blocks = 1;
  if (blocks > 2048) blocks = 2048;
  return static_cast<int>(blocks);
}

bool PreadFull(int fd, void* buf, size_t n, uint64_t off) {
  char* p = static_cast<char*>(buf);
  while (n > 0) {
    ssize_t r = pread(fd, p, n, static_cast<off_t>(off));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;  // short file
    p += r;
    n -= static_cast<size_t>(r);
    off += static_cast<uint64_t>(r);
  }
  return true;
}

// ---------------------------------------------------------------------------
// kPinnedBounce
// ---------------------------------------------------------------------------

class PinnedBounceReader : public DmaReader {
 public:
  PinnedBounceReader(int fd, uint64_t file_size, const DmaOptions& opt,
                     std::string* err)
      : fd_(fd), opt_(opt) {
    file_size_ = file_size;
    size_t depth = static_cast<size_t>(std::max(1, opt.depth));
    depth = std::min<size_t>(depth, 8);
    slots_.resize(depth);
    for (size_t i = 0; i < depth; ++i) {
      Slot& s = slots_[i];
      cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&s.pinned),
                                    opt.chunk_bytes, cudaHostAllocDefault);
      if (e != cudaSuccess) {
        if (err) *err = std::string("cudaHostAlloc: ") + cudaGetErrorString(e);
        return;
      }
      e = cudaMalloc(&s.dev, opt.chunk_bytes);
      if (e != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc: ") + cudaGetErrorString(e);
        return;
      }
      e = cudaMalloc(&s.sum_dev, sizeof(unsigned long long));
      if (e != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc: ") + cudaGetErrorString(e);
        return;
      }
      e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking);
      if (e != cudaSuccess) {
        if (err) *err = std::string("cudaStreamCreate: ") + cudaGetErrorString(e);
        return;
      }
      e = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming);
      if (e != cudaSuccess) {
        if (err) *err = std::string("cudaEventCreate: ") + cudaGetErrorString(e);
        return;
      }
    }
    ok_ = true;
  }

  ~PinnedBounceReader() override {
    for (Slot& s : slots_) {
      if (s.pinned) cudaFreeHost(s.pinned);
      if (s.dev) cudaFree(s.dev);
      if (s.sum_dev) cudaFree(s.sum_dev);
      if (s.stream) cudaStreamDestroy(s.stream);
      if (s.done) cudaEventDestroy(s.done);
    }
  }

  bool ok() const { return ok_; }

  bool Run(std::string* err) override {
    const uint64_t t0 = NowMicros();
    uint64_t off = 0;
    size_t idx = 0;
    while (off < file_size_) {
      const size_t n =
          static_cast<size_t>(std::min<uint64_t>(opt_.chunk_bytes, file_size_ - off));
      Slot& s = slots_[idx % slots_.size()];
      if (s.busy && !Retire(&s, err)) return false;

      if (!opt_.skip_read) {
        const uint64_t a = NowMicros();
        if (!PreadFull(fd_, s.pinned, n, off)) {
          if (err) *err = "pread failed: " + std::string(std::strerror(errno));
          return false;
        }
        stats_.read_micros += NowMicros() - a;
      }

      const uint64_t b = NowMicros();
      DMA_TRY(cudaMemsetAsync(s.sum_dev, 0, sizeof(unsigned long long), s.stream));
      DMA_TRY(cudaMemcpyAsync(s.dev, s.pinned, n, cudaMemcpyHostToDevice, s.stream));
      stats_.copy_micros += NowMicros() - b;
      ChecksumKernel<<<ChecksumBlocks(n / 8), 256, 0, s.stream>>>(
          static_cast<const unsigned long long*>(s.dev), n / 8, s.sum_dev);
      DMA_TRY(cudaGetLastError());
      DMA_TRY(cudaEventRecord(s.done, s.stream));
      s.busy = true;

      stats_.bytes += n;
      off += n;
      ++idx;
    }
    for (Slot& s : slots_) {
      if (s.busy && !Retire(&s, err)) return false;
    }
    stats_.wall_micros = NowMicros() - t0;
    return true;
  }

 private:
  struct Slot {
    unsigned char* pinned = nullptr;
    void* dev = nullptr;
    unsigned long long* sum_dev = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    bool busy = false;
  };

  bool Retire(Slot* s, std::string* err) {
    const uint64_t a = NowMicros();
    DMA_TRY(cudaEventSynchronize(s->done));
    stats_.wait_micros += NowMicros() - a;
    unsigned long long sum = 0;
    DMA_TRY(cudaMemcpy(&sum, s->sum_dev, sizeof(sum), cudaMemcpyDeviceToHost));
    gpu_checksum_ ^= static_cast<uint64_t>(sum);
    s->busy = false;
    return true;
  }

  int fd_;
  DmaOptions opt_;
  std::vector<Slot> slots_;
  bool ok_ = false;
};

// ---------------------------------------------------------------------------
// kHostMap
// ---------------------------------------------------------------------------

class HostMapReader : public DmaReader {
 public:
  HostMapReader(int fd, uint64_t file_size, std::string* err) {
    file_size_ = file_size;
    // cudaHostRegister() rejects read-only mappings ("invalid argument"), so
    // map the file writable (MAP_PRIVATE: we never write, it stays COW).
    void* p = mmap(nullptr, static_cast<size_t>(file_size),
                   PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      if (err) *err = std::string("mmap: ") + std::strerror(errno);
      return;
    }
    base_ = static_cast<unsigned char*>(p);
    cudaError_t e = cudaHostRegister(base_, static_cast<size_t>(file_size),
                                     cudaHostRegisterMapped);
    if (e != cudaSuccess) {
      if (err) {
        *err = std::string("cudaHostRegister: ") + cudaGetErrorString(e) +
               " (try a smaller --size_mb, or raise ulimit -l)";
      }
      return;
    }
    registered_ = true;
    ok_ = true;
  }

  ~HostMapReader() override {
    if (registered_ && base_) cudaHostUnregister(base_);
    if (base_) munmap(base_, static_cast<size_t>(file_size_));
  }

  bool ok() const { return ok_; }

  bool Run(std::string* err) override {
    const uint64_t t0 = NowMicros();
    // Release every resource taken so far, whatever DMA_TRY path we leave on.
    struct Cleanup {
      unsigned long long* sum = nullptr;
      cudaEvent_t start = nullptr;
      cudaEvent_t stop = nullptr;
      ~Cleanup() {
        if (stop != nullptr) cudaEventDestroy(stop);
        if (start != nullptr) cudaEventDestroy(start);
        if (sum != nullptr) cudaFree(sum);
      }
    } cleanup;
    DMA_TRY(cudaMalloc(&cleanup.sum, sizeof(unsigned long long)));
    DMA_TRY(cudaMemset(cleanup.sum, 0, sizeof(unsigned long long)));
    DMA_TRY(cudaEventCreate(&cleanup.start));
    DMA_TRY(cudaEventCreate(&cleanup.stop));
    const size_t n_words = static_cast<size_t>(file_size_) / 8;
    DMA_TRY(cudaEventRecord(cleanup.start));
    ChecksumKernel<<<ChecksumBlocks(n_words), 256>>>(
        reinterpret_cast<const unsigned long long*>(base_), n_words, cleanup.sum);
    DMA_TRY(cudaGetLastError());
    DMA_TRY(cudaEventRecord(cleanup.stop));
    DMA_TRY(cudaEventSynchronize(cleanup.stop));
    float ms = 0;
    DMA_TRY(cudaEventElapsedTime(&ms, cleanup.start, cleanup.stop));
    stats_.copy_micros = static_cast<uint64_t>(ms * 1000.0f);
    unsigned long long sum = 0;
    DMA_TRY(cudaMemcpy(&sum, cleanup.sum, sizeof(sum), cudaMemcpyDeviceToHost));
    gpu_checksum_ = static_cast<uint64_t>(sum);
    stats_.bytes = file_size_;
    stats_.wall_micros = NowMicros() - t0;
    return true;
  }

 private:
  unsigned char* base_ = nullptr;
  bool registered_ = false;
  bool ok_ = false;
};

}  // namespace

const char* DmaBackendName(DmaBackend backend) {
  switch (backend) {
    case DmaBackend::kPinnedBounce:
      return "pinned";
    case DmaBackend::kHostMap:
      return "hostmap";
    case DmaBackend::kCuFile:
      return "cufile";
  }
  return "unknown";
}

bool DmaBackendSupported(DmaBackend backend, std::string* why_not) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    if (why_not) *why_not = "no CUDA device";
    return false;
  }
  switch (backend) {
    case DmaBackend::kPinnedBounce:
      return true;
    case DmaBackend::kHostMap: {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
          !prop.unifiedAddressing) {
        if (why_not) *why_not = "device cannot map host memory";
        return false;
      }
      return true;
    }
    case DmaBackend::kCuFile: {
#ifdef LEVELDB_GPU_CUFILE
      if (access("/proc/driver/nvidia-fs/version", F_OK) != 0) {
        if (why_not) {
          *why_not = "nvidia-fs kernel module not loaded (GPUDirect Storage "
                     "needs it; GeForce cards are not supported)";
        }
        return false;
      }
      return true;
#else
      if (why_not) *why_not = "built without LEVELDB_GPU_CUFILE";
      return false;
#endif
    }
  }
  if (why_not) *why_not = "unknown backend";
  return false;
}

DmaReader* DmaReader::Open(const std::string& path, DmaBackend backend,
                           const DmaOptions& options, std::string* err) {
  std::string why;
  if (!DmaBackendSupported(backend, &why)) {
    if (err) *err = std::string(DmaBackendName(backend)) + ": " + why;
    return nullptr;
  }
  const int fd = open(path.c_str(),
                      O_RDONLY | (options.odirect ? O_DIRECT : 0));
  if (fd < 0) {
    if (err) *err = "open(" + path + "): " + std::strerror(errno);
    return nullptr;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0) {
    if (err) *err = "fstat: " + std::string(std::strerror(errno));
    close(fd);
    return nullptr;
  }
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  DmaReader* reader = nullptr;
  switch (backend) {
    case DmaBackend::kPinnedBounce: {
      auto* r = new PinnedBounceReader(fd, size, options, err);
      if (r->ok()) reader = r; else delete r;
      break;
    }
    case DmaBackend::kHostMap: {
      auto* r = new HostMapReader(fd, size, err);
      if (r->ok()) {
        reader = r;
        // The mapping keeps the pages resident; the descriptor is no longer
        // needed and must not stay open for the lifetime of the database.
        close(fd);
      } else {
        delete r;
      }
      break;
    }
    case DmaBackend::kCuFile:
      if (err) *err = "cufile backend not implemented in this build";
      break;
  }
  // PinnedBounceReader keeps reading through the descriptor; every reader that
  // does not take ownership of it (and every failure above) must close it.
  if (reader == nullptr) close(fd);
  return reader;
}

uint64_t ChecksumHost(const void* data, size_t bytes) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  const size_t n_words = bytes / 8;
  uint64_t acc = 0;
  for (size_t i = 0; i < n_words; ++i) {
    uint64_t w = 0;
    std::memcpy(&w, p + i * 8, sizeof(w));
    acc ^= w * kMix;
  }
  return acc;
}

}  // namespace gpu
}  // namespace leveldb
