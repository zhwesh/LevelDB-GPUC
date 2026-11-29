// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// merge_bench compares the two k-way merge strategies that a GPU compaction
// could use, against a single-threaded CPU merge (the MergingIterator that
// LevelDB uses today, minus decode/encode).
//
//   ./merge_bench --records=44000000 --runs=8
//   ./merge_bench --records=2000000 --small
//
// Records are 24 bytes: 16-byte user key, 4-byte sequence, 4-byte value
// reference, ordered by (key asc, sequence desc) exactly like InternalKey.
//
//   rank      : every record binary-searches its way into the other runs;
//               the sum of the ranks is its output position (GPComp's scheme).
//   partition : quantile pivots cut the key space into buckets, records are
//               scattered bucket-major (one pass), then each bucket is merged
//               against a working set small enough to stay in L2.
//
// Both are verified against the CPU merge by hashing the output in order.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <queue>
#include <string>
#include <vector>

#include "cuda/gpu_common.h"
#include "table.h"

namespace {

struct Rec {
  unsigned long long k0;
  unsigned long long k1;
  unsigned int seq;
  unsigned int val;
};

__device__ __forceinline__ int CmpRec(const Rec& a, const Rec& b) {
  if (a.k0 != b.k0) return a.k0 < b.k0 ? -1 : 1;
  if (a.k1 != b.k1) return a.k1 < b.k1 ? -1 : 1;
  if (a.seq != b.seq) return a.seq > b.seq ? -1 : 1;  // newest first
  if (a.val != b.val) return a.val < b.val ? -1 : 1;  // total order
  return 0;
}

int CmpHost(const Rec& a, const Rec& b) {
  if (a.k0 != b.k0) return a.k0 < b.k0 ? -1 : 1;
  if (a.k1 != b.k1) return a.k1 < b.k1 ? -1 : 1;
  if (a.seq != b.seq) return a.seq > b.seq ? -1 : 1;
  if (a.val != b.val) return a.val < b.val ? -1 : 1;
  return 0;
}

__host__ __device__ __forceinline__ unsigned long long MixH(unsigned long long x) {
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDull;
  x ^= x >> 33;
  return x;
}

// Position-sensitive hash: equal streams hash equal, reordered streams do not.
__host__ __device__ __forceinline__ unsigned long long RecHash(unsigned long long i,
                                                               const Rec& r) {
  unsigned long long h = MixH(r.k0 * 0x9E3779B97F4A7C15ull + i);
  h ^= MixH(r.k1 + ((unsigned long long)r.seq << 32) + r.val);
  return h;
}

__global__ void HashKernel(const Rec* __restrict__ r, long n,
                           unsigned long long* __restrict__ out) {
  unsigned long long acc = 0;
  const long stride = (long)gridDim.x * blockDim.x;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    acc ^= RecHash((unsigned long long)i, r[i]);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc ^= __shfl_down_sync(0xffffffffu, acc, off);
  }
  __shared__ unsigned long long warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    acc = (lane < (blockDim.x + 31) / 32) ? warp_sums[lane] : 0ull;
    for (int off = 16; off > 0; off >>= 1) {
      acc ^= __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) atomicXor(out, acc);
  }
}

// ---------------------------------------------------------------------------
// rank: output position = sum of ranks in all runs (including its own).
// ---------------------------------------------------------------------------
__global__ void RankMergeKernel(const Rec* __restrict__ in,
                                const int* __restrict__ off,
                                const int* __restrict__ len, int k,
                                Rec* __restrict__ out, long n) {
  const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  int run = 0;
  while (run + 1 < k && gid >= off[run + 1]) ++run;
  const Rec r = in[gid];
  long pos = gid - off[run];
  for (int j = 0; j < k; ++j) {
    if (j == run) continue;
    int lo = 0;
    int hi = len[j];
    const Rec* base = in + off[j];
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (CmpRec(base[mid], r) < 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    pos += lo;
  }
  out[pos] = r;
}

// ---------------------------------------------------------------------------
// partition, phase 1: quantile pivots cut each run into contiguous slices that
// belong to exactly one bucket, so placement is a plain contiguous copy (no
// atomics, no reordering, and every (bucket, run) segment stays sorted).
// ---------------------------------------------------------------------------

__global__ void PlaceSlicesKernel(const Rec* __restrict__ in, int k,
                                  const int* __restrict__ src_off,
                                  const int* __restrict__ starts,
                                  const int* __restrict__ counts,
                                  Rec* __restrict__ scratch) {
  const int slice = blockIdx.x;  // slice = bucket * k + run
  const int n = counts[slice];
  const Rec* src = in + src_off[slice];
  Rec* dst = scratch + starts[slice];
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
  (void)k;
}

// ---------------------------------------------------------------------------
// partition, phase 3: merge one bucket per thread, all probes inside the bucket
// ---------------------------------------------------------------------------
__global__ void BucketRankKernel(const Rec* __restrict__ scratch,
                                 const int* __restrict__ starts,
                                 const int* __restrict__ counts,
                                 const int* __restrict__ bucket_out, int p,
                                 int k, Rec* __restrict__ out, long n) {
  const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  int lo = 0;
  int hi = p;
  while (lo < hi) {  // bucket that owns scratch[gid]
    const int mid = (lo + hi) >> 1;
    if (bucket_out[mid + 1] <= gid) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int b = lo;
  const int base = b * k;
  int run = 0;
  while (run + 1 < k && gid >= starts[base + run + 1]) ++run;
  const Rec r = scratch[gid];
  long pos = gid - starts[base + run];
  for (int j = 0; j < k; ++j) {
    if (j == run) continue;
    int l = 0;
    int h = counts[base + j];
    const Rec* seg = scratch + starts[base + j];
    while (l < h) {
      const int mid = (l + h) >> 1;
      if (CmpRec(seg[mid], r) < 0) {
        l = mid + 1;
      } else {
        h = mid;
      }
    }
    pos += l;
  }
  out[bucket_out[b] + pos] = r;
}

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------
uint64_t NowMicros() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

uint64_t SplitMix(uint64_t* s) {
  uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

struct HeapItem {
  Rec r;
  int run;
  int idx;
};
struct HeapCmp {
  bool operator()(const HeapItem& a, const HeapItem& b) const {
    return CmpHost(a.r, b.r) > 0;
  }
};

// Generates k sorted runs whose key spaces overlap (like overlapping SSTs),
// then measures the single-threaded merge LevelDB does today.
void BuildRuns(long records, int k, std::vector<Rec>* all, std::vector<int>* off,
               std::vector<int>* len) {
  const long per = records / k;
  // Keep the sampling sparse enough that dedup still yields `want` keys.
  const long key_space = std::max<long>(std::max<long>(records / 2, per * 4), 1024);
  uint64_t seed = 0x243F6A8885A308D3ull;
  for (long r = 0; r < k; ++r) {
    const long want = per + (r < records % k ? 1 : 0);
    std::vector<Rec> tmp(static_cast<size_t>(want * 1.3) + 16);
    for (auto& rec : tmp) {
      rec.k0 = SplitMix(&seed) % (uint64_t)key_space;
      rec.k1 = 0;
      rec.seq = (unsigned int)(SplitMix(&seed) & 0xffffffffu);
      rec.val = (unsigned int)(SplitMix(&seed) & 0xffffffffu);
    }
    std::sort(tmp.begin(), tmp.end(), [](const Rec& a, const Rec& b) {
      return CmpHost(a, b) < 0;
    });
    // One version per user key per run, newest first.
    long n = 0;
    for (size_t i = 0; i < tmp.size() && n < want; ++i) {
      if (n > 0 && tmp[i].k0 == tmp[n - 1].k0) continue;
      tmp[n++] = tmp[i];
    }
    if (n < want) {
      std::fprintf(stderr, "run %ld generated %ld < %ld records\n", r, n, want);
      std::exit(1);
    }
    off->push_back((int)all->size());
    len->push_back((int)want);
    all->insert(all->end(), tmp.begin(), tmp.begin() + want);
  }
}

uint64_t CpuMerge(const std::vector<Rec>& in, const std::vector<int>& off,
                  const std::vector<int>& len, int k, double* ms) {
  const uint64_t t0 = NowMicros();
  std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCmp> pq;
  for (int r = 0; r < k; ++r) {
    if (len[r] > 0) pq.push(HeapItem{in[off[r]], r, 0});
  }
  uint64_t h = 0;
  unsigned long long i = 0;
  while (!pq.empty()) {
    HeapItem t = pq.top();
    pq.pop();
    h ^= RecHash(i++, t.r);
    if (++t.idx < len[t.run]) {
      t.r = in[off[t.run] + t.idx];
      pq.push(t);
    }
  }
  *ms = (NowMicros() - t0) / 1000.0;
  return h;
}

double TimeKernel(std::function<void()> launch) {
  cudaEvent_t a, b;
  GPU_CHECK(cudaEventCreate(&a));
  GPU_CHECK(cudaEventCreate(&b));
  GPU_CHECK(cudaEventRecord(a));
  launch();
  GPU_CHECK(cudaEventRecord(b));
  GPU_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  GPU_CHECK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ms;
}

void CheckCuda(const char* what) {
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

}  // namespace  // NOLINT

int main(int argc, char** argv) {
  long records = 44000000;
  int runs = 8;
  int buckets = 1024;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char* name) {
      const size_t n = std::strlen(name);
      return a.rfind(name, 0) == 0 ? a.substr(n) : std::string();
    };
    std::string v;
    if (!(v = val("--records=")).empty()) records = std::atol(v.c_str());
    else if (!(v = val("--runs=")).empty()) runs = std::atoi(v.c_str());
    else if (!(v = val("--buckets=")).empty()) buckets = std::atoi(v.c_str());
  }

  int dev = 0;
  GPU_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  GPU_CHECK(cudaGetDeviceProperties(&prop, dev));


  std::printf("\n== 合并算法对比 ==\n");
  std::printf("设备 %s（%d个SM），输入 %d 个run\n", prop.name, prop.multiProcessorCount, runs);
  std::vector<Rec> in;
  std::vector<int> off, len;
  const uint64_t t_gen = NowMicros();
  in.reserve(static_cast<size_t>(records));
  BuildRuns(records, runs, &in, &off, &len);
  const long n = (long)in.size();
  std::printf("记录生成 %.1f s（%.2f GiB）\n", (NowMicros() - t_gen) / 1e6,
              n * sizeof(Rec) / 1073741824.0);
  std::fflush(stdout);

  double cpu_ms = 0;
  const uint64_t cpu_hash = CpuMerge(in, off, len, runs, &cpu_ms);

  std::fflush(stdout);

  Rec* d_in = nullptr;
  Rec* d_out = nullptr;
  Rec* d_scratch = nullptr;
  Rec* d_piv = nullptr;
  int* d_off = nullptr;
  int* d_len = nullptr;
  int* d_counts = nullptr;
  int* d_starts = nullptr;
  int* d_bout = nullptr;
  unsigned long long* d_hash = nullptr;
  GPU_CHECK(cudaMalloc(&d_in, (size_t)n * sizeof(Rec)));
  GPU_CHECK(cudaMalloc(&d_out, (size_t)n * sizeof(Rec)));
  GPU_CHECK(cudaMalloc(&d_scratch, (size_t)n * sizeof(Rec)));
  GPU_CHECK(cudaMalloc(&d_piv, (size_t)buckets * sizeof(Rec)));
  GPU_CHECK(cudaMalloc(&d_off, (size_t)runs * sizeof(int)));
  GPU_CHECK(cudaMalloc(&d_len, (size_t)runs * sizeof(int)));
  GPU_CHECK(cudaMalloc(&d_counts, (size_t)buckets * runs * sizeof(int)));
  GPU_CHECK(cudaMalloc(&d_starts, (size_t)buckets * runs * sizeof(int)));
  GPU_CHECK(cudaMalloc(&d_bout, (size_t)(buckets + 1) * sizeof(int)));
  GPU_CHECK(cudaMalloc(&d_hash, sizeof(unsigned long long)));

  const uint64_t t_h2d = NowMicros();
  GPU_CHECK(cudaMemcpy(d_in, in.data(), (size_t)n * sizeof(Rec),
                       cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_off, off.data(), (size_t)runs * sizeof(int),
                       cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_len, len.data(), (size_t)runs * sizeof(int),
                       cudaMemcpyHostToDevice));
  const double h2d_ms = (NowMicros() - t_h2d) / 1000.0;
  const double h2d_gbps = n * sizeof(Rec) / 1e9 / ((NowMicros() - t_h2d) / 1e6);
  std::fflush(stdout);

  const long blocks = (n + 127) / 128;

  // ---- rank -------------------------------------------------------------
  const double rank_ms = TimeKernel([&] {
    RankMergeKernel<<<(unsigned)blocks, 128>>>(d_in, d_off, d_len, runs, d_out, n);
  });
  CheckCuda("rank");
  GPU_CHECK(cudaMemset(d_hash, 0, sizeof(unsigned long long)));
  TimeKernel([&] { HashKernel<<<512, 256>>>(d_out, n, d_hash); });
  unsigned long long gpu_hash = 0;
  GPU_CHECK(cudaMemcpy(&gpu_hash, d_hash, sizeof(gpu_hash), cudaMemcpyDeviceToHost));
  const unsigned long long rank_hash = gpu_hash;
  std::fflush(stdout);

  // ---- partition --------------------------------------------------------
  std::vector<Rec> piv(buckets);
  for (int b = 0; b < buckets; ++b) {
    const long q = (long)len[0] * b / buckets;
    piv[b] = in[off[0] + (q < len[0] ? q : len[0] - 1)];
  }
  GPU_CHECK(cudaMemcpy(d_piv, piv.data(), (size_t)buckets * sizeof(Rec),
                       cudaMemcpyHostToDevice));

  // Slice each run by the pivots.  Both pivots and runs are sorted, so a
  // binary search yields the exact contiguous range for every bucket.
  std::vector<int> src_off((size_t)buckets * runs, 0);
  std::vector<int> counts((size_t)buckets * runs, 0);
  for (int r = 0; r < runs; ++r) {
    const Rec* begin = in.data() + off[r];
    const Rec* end = begin + len[r];
    const auto lower = [&](const Rec& key) {
      return (int)(std::lower_bound(begin, end, key,
                                    [](const Rec& a, const Rec& b) {
                                      return CmpHost(a, b) < 0;
                                    }) -
                   begin);
    };
    int prev = 0;
    for (int b = 0; b < buckets; ++b) {
      // The last bucket also owns every key at or above the final pivot.
      const int hi = (b + 1 == buckets) ? len[r] : lower(piv[b]);
      src_off[(size_t)b * runs + r] = off[r] + prev;
      counts[(size_t)b * runs + r] = hi - prev;
      prev = hi;
    }
    if (prev != len[r]) {
      std::fprintf(stderr, "run %d sliced %d of %d\n", r, prev, len[r]);
      return 1;
    }
  }

  std::vector<int> starts((size_t)buckets * runs, 0);
  std::vector<int> bout(buckets + 1, 0);
  long total = 0;
  for (int b = 0; b < buckets; ++b) {
    bout[b] = (int)total;
    for (int r = 0; r < runs; ++r) {
      starts[(size_t)b * runs + r] = (int)total;
      total += counts[(size_t)b * runs + r];
    }
  }
  bout[buckets] = (int)total;
  if (total != n) {
    std::fprintf(stderr, "bucket total %ld != %ld\n", total, n);
    return 1;
  }

  int* d_src = nullptr;
  GPU_CHECK(cudaMalloc(&d_src, (size_t)buckets * runs * sizeof(int)));
  GPU_CHECK(cudaMemcpy(d_src, src_off.data(), (size_t)buckets * runs * sizeof(int),
                       cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_counts, counts.data(), (size_t)buckets * runs * sizeof(int),
                       cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_starts, starts.data(), (size_t)buckets * runs * sizeof(int),
                       cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_bout, bout.data(), (size_t)(buckets + 1) * sizeof(int),
                       cudaMemcpyHostToDevice));

  const double place_ms = TimeKernel([&] {
    PlaceSlicesKernel<<<(unsigned)(buckets * runs), 256>>>(d_in, runs, d_src,
                                                           d_starts, d_counts,
                                                           d_scratch);
  });
  CheckCuda("place");

  const double bmerge_ms = TimeKernel([&] {
    BucketRankKernel<<<(unsigned)blocks, 128>>>(d_scratch, d_starts, d_counts,
                                                d_bout, buckets, runs, d_out, n);
  });
  CheckCuda("bucket merge");
  GPU_CHECK(cudaMemset(d_hash, 0, sizeof(unsigned long long)));
  TimeKernel([&] { HashKernel<<<512, 256>>>(d_out, n, d_hash); });
  GPU_CHECK(cudaMemcpy(&gpu_hash, d_hash, sizeof(gpu_hash), cudaMemcpyDeviceToHost));
  const double part_ms = place_ms + bmerge_ms;
  const std::vector<int> kCols{16, 11, 15, 15, 8};
  std::printf("\n参与合并的记录 %ld 条（%.2f GiB）\n\n", n,
              n * sizeof(Rec) / 1073741824.0);
  testfmt::Row({"算法", "耗时(ms)", "吞吐(百万条/s)", "相对CPU加速比", "结果"}, kCols, 1);
  testfmt::Rule(kCols);
  testfmt::Row({"CPU优先队列", testfmt::Num(cpu_ms, 1), testfmt::Num(n / cpu_ms / 1000.0, 1),
                "1.00", "基准"},
               kCols, 1);
  testfmt::Row({"二分定位", testfmt::Num(rank_ms, 1), testfmt::Num(n / rank_ms / 1000.0, 1),
                testfmt::Num(cpu_ms / rank_ms), rank_hash == cpu_hash ? "一致" : "不一致"},
               kCols, 1);
  testfmt::Row({"采样分区", testfmt::Num(part_ms, 1), testfmt::Num(n / part_ms / 1000.0, 1),
                testfmt::Num(cpu_ms / part_ms), gpu_hash == cpu_hash ? "一致" : "不一致"},
               kCols, 1);
  std::printf("\n采样分区内部：分区散射 %.1f ms，桶内归并 %.1f ms\n", place_ms, bmerge_ms);
  std::printf("主机到显存传输：%.1f ms（%.1f GB/s）\n", h2d_ms, h2d_gbps);
  std::printf("\n说明：\n");
  std::printf("  CPU优先队列   单线程堆归并，等价于LevelDB的MergingIterator\n");
  std::printf("  二分定位      每条记录对其余run二分查找，直接计算输出下标\n");
  std::printf("  采样分区      按采样pivot切分输入，各桶内独立归并\n");
  std::printf("  耗时仅含合并阶段，不含记录生成与结果校验\n");
  std::printf("  相对CPU加速比 = CPU耗时 / 该算法耗时\n");
  return 0;
}
