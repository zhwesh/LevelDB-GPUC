// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// Shared CUDA helpers for the GPU compaction backend.

#ifndef LEVELDB_CUDA_GPU_COMMON_H_
#define LEVELDB_CUDA_GPU_COMMON_H_

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// Fatal CUDA error check, used by tools and by the backend's slow paths.
// The library itself must never abort: it reports failures instead. Tool code
// (cuda/dma_bench.cu and friends) may use this macro freely.
#define GPU_CHECK(expr)                                                    \
  do {                                                                     \
    cudaError_t gpu_check_err_ = (expr);                                   \
    if (gpu_check_err_ != cudaSuccess) {                                   \
      std::fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__,        \
                   __LINE__, cudaGetErrorString(gpu_check_err_), #expr);   \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

#endif  // LEVELDB_CUDA_GPU_COMMON_H_
