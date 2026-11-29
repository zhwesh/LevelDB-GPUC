// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// DmaReader hides how bytes travel from an SST file to GPU-reachable memory.
// Three backends cover the design space:
//
//   kPinnedBounce : pread() into a pinned host buffer, then cudaMemcpyAsync
//                   (copy engine) into device memory.  Portable, and the
//                   baseline used by every GPU LSM project.
//   kHostMap      : mmap() the file and cudaHostRegister() the pages, so the
//                   GPU reads host pages directly over PCIe (zero-copy).
//                   This is the user-space stand-in for "GPU direct access".
//   kCuFile       : GPUDirect Storage.  Not implemented in this build: the
//                   backend is a stub that always fails to open, because the
//                   development machine lacks the nvidia-fs kernel module and
//                   GeForce cards are not supported by cuFile.  The code is
//                   kept behind LEVELDB_GPU_CUFILE for machines that have it.
//
// All backends produce the same end-to-end checksum so the bench can prove
// that no byte was lost or reordered.

#ifndef LEVELDB_CUDA_DMA_ENGINE_H_
#define LEVELDB_CUDA_DMA_ENGINE_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace leveldb {
namespace gpu {

enum class DmaBackend {
  kPinnedBounce = 0,
  kHostMap = 1,
  kCuFile = 2,
};

const char* DmaBackendName(DmaBackend backend);

// Returns false and sets *why_not when the backend cannot be used here.
bool DmaBackendSupported(DmaBackend backend, std::string* why_not);

struct DmaOptions {
  size_t chunk_bytes = 1u << 20;  // 1 MiB
  int depth = 4;                  // chunks in flight
  bool skip_read = false;         // bench only: measure the DMA path alone
  bool odirect = false;           // bypass the page cache (needs 4 KiB alignment)
};

struct DmaStats {
  uint64_t bytes = 0;
  uint64_t read_micros = 0;  // file -> host (pread / page faults)
  uint64_t copy_micros = 0;  // host -> device DMA issue time
  uint64_t wait_micros = 0;  // blocked waiting for in-flight DMA
  uint64_t wall_micros = 0;  // whole Run()
};

class DmaReader {
 public:
  // Never returns nullptr without setting *err.
  static DmaReader* Open(const std::string& path, DmaBackend backend,
                         const DmaOptions& options, std::string* err);
  virtual ~DmaReader() {}

  // Streams the whole file through the DMA path.
  virtual bool Run(std::string* err) = 0;

  const DmaStats& stats() const { return stats_; }
  uint64_t file_size() const { return file_size_; }
  // XOR of Mix(word) over every 64-bit word that reached the GPU.  A faithful
  // transfer makes this equal to ChecksumHost() of the file contents.
  uint64_t gpu_checksum() const { return gpu_checksum_; }

 protected:
  DmaReader() {}

  DmaStats stats_;
  uint64_t file_size_ = 0;
  uint64_t gpu_checksum_ = 0;
};

// Reference implementation of the checksum, shared by the CPU and the GPU.
uint64_t ChecksumHost(const void* data, size_t bytes);

}  // namespace gpu
}  // namespace leveldb

#endif  // LEVELDB_CUDA_DMA_ENGINE_H_
