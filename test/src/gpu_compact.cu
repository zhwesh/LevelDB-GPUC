// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// gpu_compact merges a real set of .ldb files on the GPU and checks the
// result against LevelDB's own MergingIterator, byte for byte:
//
//   1. decode every input file on the GPU (blocks -> records that reference
//      their value instead of copying it),
//   2. range-partition merge: pivots sampled from the largest run, every run
//      split into buckets by binary search, buckets scattered into scratch,
//      then one rank computation per bucket,
//   3. the ordered (key, tag, value-ref) stream is handed back to the CPU,
//      which writes it with the ordinary TableBuilder,
//   4. a second .ldb is produced by the pure-CPU path (MergingIterator +
//      TableBuilder) from the same inputs; the two files must be identical.
//
//   ./gpu_compact --db=.agent/decdb --files=000021.ldb,000025.ldb --runs=4
//
// P1 scope: no dedup/tombstone handling yet (P2), no device-side encoding (P4).

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda/gpu_common.h"
#include "table.h"
#include "cuda/sst_encode.h"
#include "leveldb/comparator.h"
#include "leveldb/env.h"
#include "table/format.h"
#include "table/merger.h"
#include "leveldb/table.h"
#include "../db/dbformat.h"  // leveldb::InternalKeyComparator
#include "util/coding.h"

namespace {

constexpr int kMaxInternalKey = 24;
constexpr int kMaxRuns = 16;

struct BlockDesc {
  unsigned long long off;
  unsigned int limit;
  unsigned int num_restarts;
  unsigned int pad;
};

// key (<=16B) | tag | value reference | owning file
struct DRec {
  unsigned long long k0;
  unsigned long long k1;
  unsigned int seq;
  unsigned int type;
  unsigned int val_off;   // offset inside the owning file
  unsigned int val_len;
  unsigned int klen;      // user key length
  unsigned int file_id;
};

static_assert(sizeof(DRec) == 40, "DRec must stay 40 bytes");

// __builtin_bswap64 is a host-only builtin for nvcc (it compiles to a call to a
// __host__ function inside __device__ code), so spell the swap out.
__host__ __device__ inline unsigned long long Bswap64(unsigned long long x) {
  return ((x & 0x00000000000000FFull) << 56) | ((x & 0x000000000000FF00ull) << 40) |
         ((x & 0x0000000000FF0000ull) << 24) | ((x & 0x00000000FF000000ull) << 8) |
         ((x & 0x000000FF00000000ull) >> 8) | ((x & 0x0000FF0000000000ull) >> 24) |
         ((x & 0x00FF000000000000ull) >> 40) | ((x & 0xFF00000000000000ull) >> 56);
}

// Bytewise order: the key bytes are packed little endian into k0/k1, so a
// byteswap turns an integer compare into a lexicographic compare.
__host__ __device__ inline int CmpKey(const DRec& a, const DRec& b) {
  const unsigned long long a0 = Bswap64(a.k0), b0 = Bswap64(b.k0);
  if (a0 != b0) return a0 < b0 ? -1 : 1;
  const unsigned long long a1 = Bswap64(a.k1), b1 = Bswap64(b.k1);
  if (a1 != b1) return a1 < b1 ? -1 : 1;
  if (a.klen != b.klen) return a.klen < b.klen ? -1 : 1;
  return 0;
}

// InternalKeyComparator: user key ascending, then the 8-byte tag descending
// (higher sequence first).
__host__ __device__ inline int CmpRec(const DRec& a, const DRec& b) {
  const int c = CmpKey(a, b);
  if (c != 0) return c;
  const unsigned long long ta = ((unsigned long long)a.seq << 8) | a.type;
  const unsigned long long tb = ((unsigned long long)b.seq << 8) | b.type;
  if (ta != tb) return ta > tb ? -1 : 1;
  // Identical internal keys can exist in two input runs. LevelDB's
  // MergingIterator keeps the first child on ties, so tie-break on the file
  // index to make the order total (otherwise two records claim the same slot).
  if (a.file_id != b.file_id) return a.file_id < b.file_id ? -1 : 1;
  return 0;
}

__device__ inline const unsigned char* GetVarint32(const unsigned char* p,
                                                   unsigned int* out) {
  unsigned int v = *p;
  if ((v & 0x80u) == 0) {
    *out = v;
    return p + 1;
  }
  unsigned int shift = 7;
  unsigned int result = v & 0x7fu;
  ++p;
  while (true) {
    v = *p;
    result |= (v & 0x7fu) << shift;
    ++p;
    if ((v & 0x80u) == 0) break;
    shift += 7;
  }
  *out = result;
  return p;
}

__device__ void DecodeBlock(const unsigned char* __restrict__ raw,
                            const BlockDesc& bd, unsigned int base,
                            unsigned int file_id, DRec* __restrict__ out,
                            unsigned int* __restrict__ count) {
  const unsigned char* p = raw + bd.off;
  const unsigned char* end = p + bd.limit;
  unsigned char key[kMaxInternalKey];
  unsigned int klen = 0;
  unsigned int n = 0;
  while (p < end) {
    unsigned int shared, non_shared, vlen;
    p = GetVarint32(p, &shared);
    p = GetVarint32(p, &non_shared);
    p = GetVarint32(p, &vlen);
    for (unsigned int i = 0; i < non_shared; ++i, ++p) {
      const unsigned int at = shared + i;
      if (at < kMaxInternalKey) key[at] = *p;
    }
    klen = shared + non_shared;
    const unsigned int val_off = (unsigned int)(p - raw);
    p += vlen;
    if (out != nullptr) {
      const unsigned int u = klen >= 8 ? klen - 8 : 0;
      unsigned long long tag = 0;
      for (int i = 7; i >= 0; --i) tag = (tag << 8) | (u + i < kMaxInternalKey ? key[u + i] : 0);
      DRec r;
      r.k0 = 0;
      r.k1 = 0;
      for (unsigned int i = 0; i < u && i < 8; ++i) r.k0 |= (unsigned long long)key[i] << (8 * i);
      for (unsigned int i = 8; i < u; ++i) r.k1 |= (unsigned long long)key[i] << (8 * (i - 8));
      r.seq = (unsigned int)(tag >> 8);
      r.type = (unsigned int)(tag & 0xff);
      r.val_off = val_off;
      r.val_len = vlen;
      r.klen = u;
      r.file_id = file_id;
      out[base + n] = r;
    }
    ++n;
  }
  if (count != nullptr) count[0] = n;
}

__global__ void CountBlocks(const unsigned char* __restrict__ raw,
                            const BlockDesc* __restrict__ bd, int nblocks,
                            unsigned int* __restrict__ counts) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  unsigned int n = 0;
  DecodeBlock(raw, bd[b], 0, 0, nullptr, &n);
  counts[b] = n;
}

__global__ void DecodeAll(const unsigned char* __restrict__ raw,
                          const BlockDesc* __restrict__ bd, int nblocks,
                          const unsigned int* __restrict__ base,
                          const unsigned int* __restrict__ file_id,
                          DRec* __restrict__ out) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  DecodeBlock(raw, bd[b], base[b], file_id[b], out, nullptr);
}

__global__ void SamplePivots(const DRec* __restrict__ rec, unsigned int start,
                             unsigned int n, int npivots, DRec* __restrict__ piv) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= npivots) return;
  const unsigned int idx = (unsigned int)((unsigned long long)i * n / npivots);
  piv[i] = rec[start + (idx < n ? idx : n - 1)];
}

// lbs[r * npivots + b] = first index in run r whose key >= pivot[b]
__global__ void LowerBounds(const DRec* __restrict__ rec,
                            const unsigned int* __restrict__ run_off,
                            const unsigned int* __restrict__ run_len, int runs,
                            const DRec* __restrict__ piv, int npivots,
                            unsigned int* __restrict__ lbs) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = runs * npivots;
  if (t >= total) return;
  const int r = t / npivots;
  const int b = t - r * npivots;
  unsigned int lo = run_off[r];
  unsigned int hi = lo + run_len[r];

  for (int it = 0; it < 32 && lo < hi; ++it) {
    const unsigned int mid = lo + ((hi - lo) >> 1);
    // Key-only comparison: BucketRank assigns records to buckets by key, so the
    // slice boundaries have to use the same rule. CmpRec would push records that
    // share a user key with the pivot (but carry a different tag) into the
    // neighbouring bucket.
    const int c = CmpKey(rec[mid], piv[b]);

    if (c < 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  lbs[t] = lo;
}

// Copies slice (r, b) = rec[lbs[t] .. lbs[t+1]) into scratch at slice_off[t].
// The end of the last slice of each run is run_off[r] + run_len[r].
__global__ void CopySlices(const DRec* __restrict__ rec,
                           const unsigned int* __restrict__ run_off,
                           const unsigned int* __restrict__ run_end,
                           const unsigned int* __restrict__ lbs,
                           const unsigned int* __restrict__ slice_off, int runs,
                           int npivots, DRec* __restrict__ scratch) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= runs * npivots) return;
  const int r = t / npivots;
  const int b = t % npivots;
  const unsigned int lo = (b == 0) ? run_off[r] : lbs[t];
  const unsigned int hi = (b + 1 < npivots) ? lbs[r * npivots + b + 1] : run_end[r];
  // slice_off is bucket-major (b * runs + r), not run-major like t.
  unsigned int dst = slice_off[b * runs + r];
  for (unsigned int i = lo; i < hi; ++i) scratch[dst++] = rec[i];
}

// For every record in scratch: find its bucket, then its rank inside that
// bucket by binary searching all k slices of that bucket.
__global__ void BucketRank(const DRec* __restrict__ scratch,
                           const DRec* __restrict__ piv, int npivots,
                           const unsigned int* __restrict__ bucket_off,
                           const unsigned int* __restrict__ slice_off,
                           const unsigned int* __restrict__ slice_end, int runs,
                           unsigned int total, DRec* __restrict__ out,
                           unsigned int* __restrict__ dbg) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if ((unsigned int)t >= total) return;
  const DRec x = scratch[t];
  // Bucket of this record: binary search the pivot keys.
  int lo = 0, hi = npivots - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (CmpKey(x, piv[mid]) >= 0) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int b = lo;
  unsigned int pos = 0;
  for (int r = 0; r < runs; ++r) {
    const int idx = b * runs + r;
    const int s = (int)slice_off[idx];
    int s0 = s, s1 = (int)slice_end[idx];
    // rank of x inside this slice
    while (s0 < s1) {
      const int mid = s0 + (s1 - s0) / 2;
      if (CmpRec(scratch[mid], x) < 0) {
        s0 = mid + 1;
      } else {
        s1 = mid;
      }
    }
    pos += (unsigned int)(s0 - s);
  }
  const unsigned int idx = bucket_off[b] + pos;
  if (idx < total) {
    out[idx] = x;
  } else if (dbg != nullptr) {
    atomicAdd(dbg, 1u);
  }
}

uint64_t NowMicros() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

template <typename F>
double TimeMs(F launch) {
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
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

struct RunInput {
  std::string name;
  std::vector<unsigned char> raw;
  std::vector<BlockDesc> blocks;  // offsets relative to this run
};

// Parses footer + index block, returns the data blocks of one .ldb.
bool LoadRun(leveldb::Env* env, const std::string& path, RunInput* run) {
  leveldb::RandomAccessFile* file = nullptr;
  leveldb::Status st = env->NewRandomAccessFile(path, &file);
  if (!st.ok()) {
    std::fprintf(stderr, "%s: %s\n", path.c_str(), st.ToString().c_str());
    return false;
  }
  uint64_t fsize = 0;
  env->GetFileSize(path, &fsize);
  run->raw.resize(fsize);
  {
    leveldb::Slice s;
    char* scratch = nullptr;
    st = file->Read(0, fsize, &s, scratch);
    delete[] scratch;
    if (!st.ok() || s.size() != fsize) {
      std::fprintf(stderr, "%s: short read\n", path.c_str());
      return false;
    }
    memcpy(run->raw.data(), s.data(), s.size());
  }
  delete file;

  leveldb::Footer footer;
  leveldb::Slice input((const char*)run->raw.data() + fsize - leveldb::Footer::kEncodedLength,
                       leveldb::Footer::kEncodedLength);
  if (!footer.DecodeFrom(&input).ok()) {
    std::fprintf(stderr, "%s: bad footer\n", path.c_str());
    return false;
  }
  const leveldb::BlockHandle ih = footer.index_handle();
  const unsigned char* idx = run->raw.data() + ih.offset();
  const unsigned int isize = (unsigned int)ih.size();
  const unsigned int nrestarts = leveldb::DecodeFixed32((const char*)idx + isize - 4);
  const unsigned int limit = isize - 4 - 4 * nrestarts;
  const char* p = (const char*)idx;
  const char* end = p + limit;
  while (p < end) {
    uint32_t shared, non_shared, vlen;
    p = leveldb::GetVarint32Ptr(p, end, &shared);
    p = leveldb::GetVarint32Ptr(p, end, &non_shared);
    p = leveldb::GetVarint32Ptr(p, end, &vlen);
    p += non_shared;
    uint64_t off = 0, sz = 0;
    p = leveldb::GetVarint64Ptr(p, p + vlen, &off);
    p = leveldb::GetVarint64Ptr(p, p + vlen, &sz);
    BlockDesc bd;
    bd.off = off;
    bd.num_restarts = leveldb::DecodeFixed32((const char*)run->raw.data() + off + sz - 4);
    bd.limit = (unsigned int)(sz - 4 - 4 * bd.num_restarts);
    bd.pad = 0;
    if (run->raw[off + sz] != 0) {
      std::fprintf(stderr, "%s: compressed block, unsupported\n", path.c_str());
      return false;
    }
    run->blocks.push_back(bd);
  }
  return true;
}


bool ReadFile(leveldb::Env* env, const std::string& path, std::vector<unsigned char>* out) {
  leveldb::RandomAccessFile* f = nullptr;
  if (!env->NewRandomAccessFile(path, &f).ok()) return false;
  uint64_t sz = 0;
  env->GetFileSize(path, &sz);
  out->resize(sz);
  leveldb::Slice s;
  char* scratch = nullptr;
  const leveldb::Status st = f->Read(0, sz, &s, scratch);
  delete[] scratch;
  if (!st.ok()) {
    delete f;
    return false;
  }
  out->resize(s.size());
  // Copy before closing: PosixRandomAccessFile may return a slice that points
  // straight into an mmap owned by the file object.
  memcpy(out->data(), s.data(), s.size());
  delete f;
  return true;
}

}  // namespace  // NOLINT

int main(int argc, char** argv) {
  std::string db, files_arg, out_gpu, out_cpu;
  bool gpu_encode = false;
  int runs_wanted = 4;
  int npivots = 1024;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--db=", 0) == 0) db = a.substr(5);
    if (a.rfind("--files=", 0) == 0) files_arg = a.substr(8);
    if (a.rfind("--runs=", 0) == 0) runs_wanted = std::atoi(a.c_str() + 7);
    if (a.rfind("--pivots=", 0) == 0) npivots = std::atoi(a.c_str() + 9);
    if (a.rfind("--out_gpu=", 0) == 0) out_gpu = a.substr(10);
    if (a.rfind("--out_cpu=", 0) == 0) out_cpu = a.substr(10);
    if (a == "--gpu_encode") gpu_encode = true;
  }
  if (db.empty()) {
    std::fprintf(stderr, "usage: gpu_compact --db=DIR [--files=a.ldb,b.ldb] [--runs=N]\n");
    return 1;
  }
  if (out_gpu.empty()) out_gpu = ".agent/gpu_out.ldb";
  if (out_cpu.empty()) out_cpu = ".agent/cpu_out.ldb";
  if (npivots < 1) npivots = 1;
  if (npivots > 16384) npivots = 16384;

  leveldb::Env* env = leveldb::Env::Default();

  // ---- pick input files ---------------------------------------------------
  std::vector<std::string> names;
  if (!files_arg.empty()) {
    size_t pos = 0;
    while (pos < files_arg.size()) {
      const size_t comma = files_arg.find(',', pos);
      const std::string n = files_arg.substr(pos, comma == std::string::npos
                                                      ? std::string::npos
                                                      : comma - pos);
      if (!n.empty()) names.push_back(n);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  } else {
    std::vector<std::string> all;
    env->GetChildren(db, &all);
    std::vector<std::pair<uint64_t, std::string>> sized;
    for (const std::string& n : all) {
      if (n.size() < 5 || n.compare(n.size() - 4, 4, ".ldb") != 0) continue;
      uint64_t sz = 0;
      if (env->GetFileSize(db + "/" + n, &sz).ok()) sized.push_back({sz, n});
    }
    std::sort(sized.begin(), sized.end(), std::greater<std::pair<uint64_t, std::string>>());
    for (int i = 0; i < runs_wanted && i < (int)sized.size(); ++i) names.push_back(sized[i].second);
  }
  if (names.empty() || names.size() > (size_t)kMaxRuns) {
    std::fprintf(stderr, "need 1..%d input files\n", kMaxRuns);
    return 1;
  }
  const int runs = (int)names.size();

  std::vector<RunInput> inputs(runs);
  size_t raw_total = 0;
  for (int r = 0; r < runs; ++r) {
    inputs[r].name = db + "/" + names[r];
    if (!LoadRun(env, inputs[r].name, &inputs[r])) return 1;
    raw_total += inputs[r].raw.size();
  }

  // ---- concatenate raw bytes, rewrite block offsets -----------------------
  std::vector<BlockDesc> bd;
  std::vector<unsigned int> bd_file;
  std::vector<unsigned long long> run_raw_off(runs, 0);
  {
    unsigned long long at = 0;
    for (int r = 0; r < runs; ++r) {
      run_raw_off[r] = at;
      for (const BlockDesc& b : inputs[r].blocks) {
        BlockDesc nb = b;
        nb.off = b.off + at;
        bd.push_back(nb);
        bd_file.push_back((unsigned int)r);
      }
      at += inputs[r].raw.size();
    }
  }
  std::vector<unsigned char> raw_all(raw_total);
  {
    size_t at = 0;
    for (int r = 0; r < runs; ++r) {
      memcpy(raw_all.data() + at, inputs[r].raw.data(), inputs[r].raw.size());
      at += inputs[r].raw.size();
    }
  }

  const double t_start = NowMicros() / 1000.0;
  unsigned char* d_raw = nullptr;
  BlockDesc* d_bd = nullptr;
  unsigned int* d_bdfile = nullptr;
  unsigned int* d_cnt = nullptr;
  unsigned int* d_base = nullptr;
  DRec* d_rec = nullptr;
  GPU_CHECK(cudaMalloc(&d_raw, raw_total));
  GPU_CHECK(cudaMalloc(&d_bd, bd.size() * sizeof(BlockDesc)));
  GPU_CHECK(cudaMalloc(&d_bdfile, bd.size() * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_cnt, bd.size() * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_base, bd.size() * sizeof(unsigned int)));

  const double h2d_ms = TimeMs([&] {
    GPU_CHECK(cudaMemcpy(d_raw, raw_all.data(), raw_total, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(d_bd, bd.data(), bd.size() * sizeof(BlockDesc),
                         cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(d_bdfile, bd_file.data(), bd_file.size() * sizeof(unsigned int),
                         cudaMemcpyHostToDevice));
  });

  const int nb = (int)bd.size();
  const int threads = 128;
  const int grid = (nb + threads - 1) / threads;
  const double count_ms = TimeMs([&] { CountBlocks<<<grid, threads>>>(d_raw, d_bd, nb, d_cnt); });
  CheckCuda("count");

  std::vector<unsigned int> cnt(nb, 0);
  GPU_CHECK(cudaMemcpy(cnt.data(), d_cnt, nb * sizeof(unsigned int), cudaMemcpyDeviceToHost));
  std::vector<unsigned int> base(nb, 0);
  std::vector<unsigned int> run_off(runs + 1, 0);  // record offsets per run
  {
    unsigned long long total = 0;
    int bi = 0;
    std::vector<unsigned int> per_run(runs, 0);
    for (int r = 0; r < runs; ++r) {
      const unsigned int first = bi;
      for (size_t b = 0; b < inputs[r].blocks.size(); ++b, ++bi) {
        base[bi] = (unsigned int)total;
        total += cnt[bi];
        per_run[r] += cnt[bi];
      }
      (void)first;
      run_off[r + 1] = run_off[r] + per_run[r];
    }
    if (total > 0xffffffffull) {
      std::fprintf(stderr, "too many records for 32-bit offsets\n");
      return 1;
    }
    GPU_CHECK(cudaMalloc(&d_rec, (size_t)total * sizeof(DRec)));
    GPU_CHECK(cudaMemcpy(d_base, base.data(), nb * sizeof(unsigned int),
                         cudaMemcpyHostToDevice));
  }
  const unsigned int total = run_off[runs];
  std::vector<unsigned int> run_len(runs);
  for (int r = 0; r < runs; ++r) run_len[r] = run_off[r + 1] - run_off[r];

  const double decode_ms = TimeMs([&] {
    DecodeAll<<<grid, threads>>>(d_raw, d_bd, nb, d_base, d_bdfile, d_rec);
  });
  CheckCuda("decode");

  // ---- range-partition merge ---------------------------------------------
  int biggest = 0;
  for (int r = 1; r < runs; ++r) {
    if (run_len[r] > run_len[biggest]) biggest = r;
  }
  if (npivots > (int)run_len[biggest]) npivots = (int)run_len[biggest];
  // Keeps the pivot kernels well-defined when the biggest run is empty:
  // npivots == 0 would make SamplePivots divide by zero and launch nothing.
  if (npivots < 1) npivots = 1;

  DRec* d_piv = nullptr;
  unsigned int* d_run_off = nullptr;
  unsigned int* d_run_len = nullptr;
  unsigned int* d_lbs = nullptr;
  GPU_CHECK(cudaMalloc(&d_piv, (size_t)npivots * sizeof(DRec)));
  GPU_CHECK(cudaMalloc(&d_run_off, runs * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_run_len, runs * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_lbs, (size_t)runs * npivots * sizeof(unsigned int)));
  GPU_CHECK(cudaMemcpy(d_run_off, run_off.data(), runs * sizeof(unsigned int),
                       cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_run_len, run_len.data(), runs * sizeof(unsigned int),
                       cudaMemcpyHostToDevice));

  const double piv_ms = TimeMs([&] {
    SamplePivots<<<(npivots + 127) / 128, 128>>>(d_rec, run_off[biggest], run_len[biggest],
                                                npivots, d_piv);
    LowerBounds<<<(runs * npivots + 127) / 128, 128>>>(d_rec, d_run_off, d_run_len, runs,
                                                       d_piv, npivots, d_lbs);
  });
  CheckCuda("pivots");
  if (std::getenv("GPU_COMPACT_DEBUG") != nullptr) {
    std::vector<DRec> pv(npivots);
    GPU_CHECK(cudaMemcpy(pv.data(), d_piv, (size_t)npivots * sizeof(DRec),
                         cudaMemcpyDeviceToHost));
    std::vector<DRec> r0(3);
    GPU_CHECK(cudaMemcpy(r0.data(), d_rec, 3 * sizeof(DRec), cudaMemcpyDeviceToHost));
    for (int i = 0; i < npivots && i < 4; ++i) {
      std::printf("piv %d: k0 %016llx k1 %016llx seq %u type %u klen %u\n", i,
                  (unsigned long long)pv[i].k0, (unsigned long long)pv[i].k1, pv[i].seq,
                  pv[i].type, pv[i].klen);
    }
    for (int i = 0; i < 3; ++i) {
      std::printf("rec %d: k0 %016llx k1 %016llx seq %u type %u klen %u\n", i,
                  (unsigned long long)r0[i].k0, (unsigned long long)r0[i].k1, r0[i].seq,
                  r0[i].type, r0[i].klen);
    }
  }
  if (std::getenv("GPU_COMPACT_DEBUG") != nullptr) {
    unsigned int ro[16] = {0}, rl[16] = {0};
    GPU_CHECK(cudaMemcpy(ro, d_run_off, runs * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(rl, d_run_len, runs * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    std::printf("device run_off:");
    for (int r = 0; r < runs; ++r) std::printf(" %u", ro[r]);
    std::printf("\n device run_len:");
    for (int r = 0; r < runs; ++r) std::printf(" %u", rl[r]);
    std::printf("\n");
  }
  std::vector<unsigned int> lbs((size_t)runs * npivots);
  GPU_CHECK(cudaMemcpy(lbs.data(), d_lbs, lbs.size() * sizeof(unsigned int),
                       cudaMemcpyDeviceToHost));
  if (std::getenv("GPU_COMPACT_DEBUG") != nullptr) {
    for (int r = 0; r < runs; ++r) std::printf("run %d: off %u len %u\n", r, run_off[r], run_len[r]);
    for (int b = 0; b < npivots && b < 12; ++b) {
      std::printf("pivot %d:", b);
      for (int r = 0; r < runs; ++r) std::printf(" %u", lbs[(size_t)r * npivots + b]);
      std::printf("\n");
    }
  }

  std::vector<unsigned int> slice_off((size_t)runs * npivots);
  std::vector<unsigned int> slice_end((size_t)runs * npivots);
  std::vector<unsigned int> bucket_off(npivots + 1, 0);
  {
    unsigned long long at = 0;
    for (int b = 0; b < npivots; ++b) {
      bucket_off[b] = (unsigned int)at;
      for (int r = 0; r < runs; ++r) {
        slice_off[(size_t)b * runs + r] = (unsigned int)at;
        // Bucket 0 owns everything below piv[0]; lbs[.][0] is the first record
        // >= piv[0] and would silently drop records that sort before it.
        const unsigned int lo =
            (b == 0) ? run_off[r] : lbs[(size_t)r * npivots + b];
        const unsigned int hi = (b + 1 < npivots) ? lbs[(size_t)r * npivots + b + 1]
                                                  : run_off[r] + run_len[r];
        slice_end[(size_t)b * runs + r] = (unsigned int)(at + (hi - lo));
        at += hi - lo;
      }
    }
    bucket_off[npivots] = (unsigned int)at;
    if (std::getenv("GPU_COMPACT_DEBUG") != nullptr) {
      std::printf("[cpu] total=%u at=%u buckets:", (unsigned)total, (unsigned)at);
      for (int b = 0; b <= npivots; ++b) std::printf(" %u", bucket_off[b]);
      std::printf("\n");
      for (int b = 0; b < npivots; ++b) {
        std::printf("[cpu] b=%d lens:", b);
        for (int r = 0; r < runs; ++r) {
          const int idx = b * runs + r;
          std::printf(" %d", (int)(slice_end[idx] - slice_off[idx]));
        }
        std::printf("\n");
      }
    }
    if (at != total) {
      std::fprintf(stderr, "slice bookkeeping broke: %llu != %u\n", at, total);
      return 1;
    }
  }

  DRec* d_scratch = nullptr;
  DRec* d_out = nullptr;
  unsigned int* d_slice_off = nullptr;
  unsigned int* d_slice_end = nullptr;
  unsigned int* d_bucket_off = nullptr;
  unsigned int* d_dbg = nullptr;
  GPU_CHECK(cudaMalloc(&d_scratch, (size_t)total * sizeof(DRec)));
  GPU_CHECK(cudaMalloc(&d_out, (size_t)total * sizeof(DRec)));
  GPU_CHECK(cudaMalloc(&d_slice_off, slice_off.size() * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_slice_end, slice_end.size() * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_bucket_off, (npivots + 1) * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_dbg, sizeof(unsigned int)));
  GPU_CHECK(cudaMemset(d_dbg, 0, sizeof(unsigned int)));
  GPU_CHECK(cudaMemcpy(d_slice_off, slice_off.data(),
                       slice_off.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_slice_end, slice_end.data(),
                       slice_end.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_bucket_off, bucket_off.data(),
                       bucket_off.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));

  unsigned int* d_run_end = nullptr;
  GPU_CHECK(cudaMalloc(&d_run_end, runs * sizeof(unsigned int)));
  {
    std::vector<unsigned int> run_end(runs);
    for (int r = 0; r < runs; ++r) run_end[r] = run_off[r] + run_len[r];
    GPU_CHECK(cudaMemcpy(d_run_end, run_end.data(), runs * sizeof(unsigned int),
                         cudaMemcpyHostToDevice));
  }

  const double place_ms = TimeMs([&] {
    CopySlices<<<(runs * npivots + 127) / 128, 128>>>(d_rec, d_run_off, d_run_end, d_lbs,
                                                      d_slice_off, runs, npivots, d_scratch);
  });
  CheckCuda("place");
  const double rank_ms = TimeMs([&] {
    BucketRank<<<(total + 255) / 256, 256>>>(d_scratch, d_piv, npivots, d_bucket_off,
                                             d_slice_off, d_slice_end, runs, total, d_out,
                                             d_dbg);
  });
  CheckCuda("rank");

  std::vector<DRec> merged(total);
  GPU_CHECK(cudaMemcpy(merged.data(), d_out, (size_t)total * sizeof(DRec),
                       cudaMemcpyDeviceToHost));
  if (std::getenv("GPU_COMPACT_DEBUG") != nullptr) {
    unsigned int overflow = 0;
    GPU_CHECK(cudaMemcpy(&overflow, d_dbg, sizeof(overflow), cudaMemcpyDeviceToHost));
    unsigned int bad = 0;
    for (unsigned int i = 0; i < total; ++i) {
      const DRec& r = merged[i];
      const bool bad_klen = (r.klen == 0 || r.klen > 16);
      const bool bad_fid = (r.file_id >= (unsigned int)runs);
      const bool bad_val = !bad_fid && ((uint64_t)r.val_off + r.val_len > raw_all.size());
      if (bad_klen || bad_fid || bad_val) ++bad;
    }
    std::printf("[debug] rank overflow=%u bad records=%u of %u\n", overflow, bad,
                (unsigned)total);
  }
  const double gpu_ms = (NowMicros() / 1000.0) - t_start;

  // ---- write the GPU-merged stream with the plain TableBuilder ------------
  leveldb::Options options;
  options.compression = leveldb::kNoCompression;
  options.block_size = 4096;
  options.block_restart_interval = 16;
  // DBImpl builds tables with the internal comparator, which is what decides
  // index-block separators; a bytewise comparator writes different index keys.
  leveldb::InternalKeyComparator ikc_for_table(leveldb::BytewiseComparator());
  options.comparator = &ikc_for_table;

  std::vector<std::string> value_buf;  // keep values alive while builder runs
  auto write_table = [&](const std::vector<std::pair<leveldb::Slice, leveldb::Slice>>& kvs,
                         const std::string& path) -> bool {
    leveldb::WritableFile* f = nullptr;
    leveldb::Status st = env->NewWritableFile(path, &f);
    if (!st.ok()) {
      std::fprintf(stderr, "%s: %s\n", path.c_str(), st.ToString().c_str());
      return false;
    }
    leveldb::TableBuilder builder(options, f);
    for (const auto& kv : kvs) builder.Add(kv.first, kv.second);
    st = builder.Finish();
    if (st.ok()) st = f->Sync();
    if (st.ok()) st = f->Close();
    delete f;
    if (!st.ok()) {
      std::fprintf(stderr, "write %s: %s\n", path.c_str(), st.ToString().c_str());
      return false;
    }
    return true;
  };

  // Rebuild internal keys from the merged records. The device-encode path
  // writes straight into one byte buffer (no per-record std::string).
  const uint64_t t_gpu0 = NowMicros();
  std::vector<std::string> key_store(gpu_encode ? 0 : total);
  std::vector<unsigned char> ikeys(gpu_encode ? (size_t)total * 24 : 0);
  std::vector<std::pair<leveldb::Slice, leveldb::Slice>> kvs;
  if (!gpu_encode) kvs.reserve(total);
  for (unsigned int i = 0; i < total; ++i) {
    const DRec& r = merged[i];
    unsigned char* dst = gpu_encode ? &ikeys[(size_t)i * 24] : nullptr;
    if (gpu_encode) {
      for (unsigned int b = 0; b < r.klen; ++b) {
        dst[b] = (unsigned char)(b < 8 ? (r.k0 >> (8 * b)) & 0xff
                                       : (r.k1 >> (8 * (b - 8))) & 0xff);
      }
      const uint64_t tag = ((uint64_t)r.seq << 8) | r.type;
      for (int b = 0; b < 8; ++b) dst[r.klen + b] = (unsigned char)((tag >> (8 * b)) & 0xff);
      continue;
    }
    std::string ikey(r.klen + 8, '\0');
    for (unsigned int b = 0; b < r.klen; ++b) {
      const unsigned int byte = b < 8 ? (unsigned int)((r.k0 >> (8 * b)) & 0xff)
                                      : (unsigned int)((r.k1 >> (8 * (b - 8))) & 0xff);
      ikey[b] = (char)byte;
    }
    const uint64_t tag = ((uint64_t)r.seq << 8) | r.type;
    for (int b = 0; b < 8; ++b) ikey[r.klen + b] = (char)((tag >> (8 * b)) & 0xff);
    key_store[i] = std::move(ikey);
    // val_off is an offset into the concatenated raw_all buffer, not into the
    // individual run buffer.
    kvs.push_back({leveldb::Slice(key_store[i]),
                   leveldb::Slice((const char*)raw_all.data() + r.val_off, r.val_len)});
  }
  gpuenc::EncodeStats enc_stats;
  bool have_enc = false;
  if (gpu_encode) {
    std::vector<unsigned int> enc_off(total), enc_len(total);
    bool ok = true;
    for (unsigned int i = 0; i < total && ok; ++i) {
      const DRec& r = merged[i];
      if (r.klen + 8 != 24) {
        std::fprintf(stderr, "gpu_encode needs 24-byte internal keys (got %u)\n", r.klen + 8);
        ok = false;
        break;
      }
      enc_off[i] = r.val_off;
      enc_len[i] = r.val_len;
    }
    std::vector<unsigned char> bytes;
    gpuenc::EncodeStats es;
    std::string enc_err;
    if (ok && !gpuenc::GpuEncodeTable(ikeys, enc_off, enc_len, raw_all, 4096, 16, &bytes, &es,
                                      &enc_err)) {
      std::fprintf(stderr, "gpu encode failed: %s\n", enc_err.c_str());
      ok = false;
    }
    if (!ok) return 1;
    enc_stats = es;
    have_enc = true;
    leveldb::WritableFile* f = nullptr;
    leveldb::Status st = env->NewWritableFile(out_gpu, &f);
    if (st.ok()) st = f->Append(leveldb::Slice((const char*)bytes.data(), bytes.size()));
    if (st.ok()) st = f->Sync();
    if (st.ok()) st = f->Close();
    delete f;
    if (!st.ok()) {
      std::fprintf(stderr, "write %s: %s\n", out_gpu.c_str(), st.ToString().c_str());
      return 1;
    }
  } else if (!write_table(kvs, out_gpu)) {
    return 1;
  }
  const double gpu_write_ms = (NowMicros() - t_gpu0) / 1000.0;

  // CPU reference: LevelDB's MergingIterator over the same files.
  const uint64_t t_cpu0 = NowMicros();
  std::vector<leveldb::Iterator*> children;
  std::vector<leveldb::Table*> tables;
  for (int r = 0; r < runs; ++r) {
    leveldb::RandomAccessFile* f = nullptr;
    env->NewRandomAccessFile(inputs[r].name, &f);
    uint64_t sz = 0;
    env->GetFileSize(inputs[r].name, &sz);
    leveldb::Table* t = nullptr;
    leveldb::Status st = leveldb::Table::Open(options, f, sz, &t);
    if (!st.ok()) {
      std::fprintf(stderr, "Table::Open %s: %s\n", inputs[r].name.c_str(), st.ToString().c_str());
      return 1;
    }
    tables.push_back(t);
    children.push_back(t->NewIterator(leveldb::ReadOptions()));
  }
  // InternalKeyComparator is what the real compaction uses; a bytewise comparator
  // would sort the 8-byte tag ascending, i.e. oldest version first.
  leveldb::InternalKeyComparator ikc(leveldb::BytewiseComparator());
  leveldb::Iterator* it = leveldb::NewMergingIterator(&ikc, children.data(), (int)children.size());
  std::vector<std::pair<std::string, std::string>> cpu_store;
  cpu_store.reserve(total);
  const uint64_t t_merge0 = NowMicros();
  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    cpu_store.emplace_back(it->key().ToString(), it->value().ToString());
  }
  const double cpu_merge_ms = (NowMicros() - t_merge0) / 1000.0;
  std::vector<std::pair<leveldb::Slice, leveldb::Slice>> cpu_kvs;
  cpu_kvs.reserve(cpu_store.size());
  for (const auto& kv : cpu_store) cpu_kvs.push_back({kv.first, kv.second});
  if (!write_table(cpu_kvs, out_cpu)) return 1;
  const double cpu_write_ms = (NowMicros() - t_cpu0) / 1000.0;
  // MergingIterator took ownership of the child iterators; deleting them here
  // as well would be a double free.
  delete it;
  for (leveldb::Table* t : tables) delete t;

  // ---- compare ------------------------------------------------------------
  std::vector<unsigned char> a, b;
  ReadFile(env, out_gpu, &a);
  ReadFile(env, out_cpu, &b);
  const bool same = a.size() == b.size() && memcmp(a.data(), b.data(), a.size()) == 0;
  const std::vector<int> kStageCols{18, 10};
  const std::vector<int> kCmpCols{18, 11, 11, 11, 13};
  std::printf("\n== 真实SST合并（%d个输入文件） ==\n", runs);
  std::printf("输入 %u条记录，%.1f MiB\n", (unsigned)total, raw_total / 1048576.0);
  std::printf("输出 %zu字节，%s\n\n", a.size(),
              same ? "与CPU路径逐字节相同" : "与CPU路径不一致");

  testfmt::Row({"合并阶段", "耗时(ms)"}, kStageCols, 1);
  testfmt::Rule(kStageCols);
  testfmt::Row({"主机到显存传输", testfmt::Num(h2d_ms)}, kStageCols, 1);
  testfmt::Row({"块计数", testfmt::Num(count_ms)}, kStageCols, 1);
  testfmt::Row({"记录解码", testfmt::Num(decode_ms)}, kStageCols, 1);
  testfmt::Row({"pivot采样", testfmt::Num(piv_ms)}, kStageCols, 1);
  testfmt::Row({"分区散射", testfmt::Num(place_ms)}, kStageCols, 1);
  testfmt::Row({"桶内归并", testfmt::Num(rank_ms)}, kStageCols, 1);
  testfmt::Rule(kStageCols);
  testfmt::Row({"合并段合计", testfmt::Num(gpu_ms)}, kStageCols, 1);

  if (have_enc) {
    std::printf("\n");
    testfmt::Row({"编码与回传阶段", "耗时(ms)"}, kStageCols, 1);
    testfmt::Rule(kStageCols);
    testfmt::Row({"块规划", testfmt::Num(enc_stats.plan_ms)}, kStageCols, 1);
    testfmt::Row({"索引与元数据", testfmt::Num(enc_stats.index_ms)}, kStageCols, 1);
    testfmt::Row({"显存分配与上传", testfmt::Num(enc_stats.alloc_ms)}, kStageCols, 1);
    testfmt::Row({"条目编码", testfmt::Num(enc_stats.encode_ms)}, kStageCols, 1);
    testfmt::Row({"restart与校验和", testfmt::Num(enc_stats.crc_ms)}, kStageCols, 1);
    testfmt::Row({"显存回传", testfmt::Num(enc_stats.d2h_ms)}, kStageCols, 1);
    testfmt::Row({"显存释放", testfmt::Num(enc_stats.free_ms)}, kStageCols, 1);
    testfmt::Row({"尾部构建", testfmt::Num(enc_stats.tail_ms)}, kStageCols, 1);
    testfmt::Rule(kStageCols);
    testfmt::Row({"编码合计", testfmt::Num(enc_stats.total_ms)}, kStageCols, 1);
    testfmt::Row({"回写段合计", testfmt::Num(gpu_write_ms)}, kStageCols, 1);
  }

  std::printf("\n整体对比\n");
  testfmt::Row({"路径", "合并(ms)", "回写(ms)", "合计(ms)", "相对CPU加速比"}, kCmpCols, 1);
  testfmt::Rule(kCmpCols);
  testfmt::Row({"CPU（迭代器合并）", testfmt::Num(cpu_merge_ms, 1),
                testfmt::Num(cpu_write_ms - cpu_merge_ms, 1), testfmt::Num(cpu_write_ms, 1),
                "1.00"},
               kCmpCols, 1);
  testfmt::Row({"GPU（分区合并）", testfmt::Num(gpu_ms, 1), testfmt::Num(gpu_write_ms, 1),
                testfmt::Num(gpu_ms + gpu_write_ms, 1),
                testfmt::Num(cpu_write_ms / (gpu_ms + gpu_write_ms))},
               kCmpCols, 1);
  std::printf("\n说明：合并段含显存分配；回写段含内部键重建与文件写入；CPU路径的合并段为");
  std::printf("MergingIterator遍历与字符串复制耗时\n");
  if (!same) {
    size_t at = 0;
    while (at < a.size() && at < b.size() && a[at] == b[at]) ++at;
    std::printf("MISMATCH at byte %zu\n", at);
    // Locate the first record that differs between the two streams.
    for (size_t i = 0; i < kvs.size() && i < cpu_kvs.size(); ++i) {
      if (kvs[i].first != cpu_kvs[i].first || kvs[i].second != cpu_kvs[i].second) {
        std::printf("first record diff at index %zu\n", i);
        const std::string gk = kvs[i].first.ToString(), ck = cpu_kvs[i].first.ToString();
        std::printf("  gpu key len=%zu:", gk.size());
        for (size_t j = 0; j < gk.size(); ++j) std::printf(" %02x", (unsigned char)gk[j]);
        std::printf(" val_len=%zu\n", kvs[i].second.size());
        std::printf("  cpu key len=%zu:", ck.size());
        for (size_t j = 0; j < ck.size(); ++j) std::printf(" %02x", (unsigned char)ck[j]);
        std::printf(" val_len=%zu\n", cpu_kvs[i].second.size());
        break;
      }
    }
    return 1;
  }
  std::printf("IDENTICAL\n");
  return 0;
}
