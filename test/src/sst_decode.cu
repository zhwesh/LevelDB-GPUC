// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// sst_decode decodes a real .ldb file on the GPU (footer -> index block ->
// data blocks -> restart array -> prefix expansion) into 32-byte records that
// carry the key, the internal-key tag and a *reference* to the value, then
// checks the result against LevelDB's own Table iterator.
//
//   ./sst_decode --file=/path/to/000123.ldb
//
// P1 scope: one thread per data block, restart groups still serial inside the
// block.  Splitting a block across warps is a later optimisation.

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda/gpu_common.h"
#include "db/dbformat.h"
#include "leveldb/env.h"
#include "leveldb/iterator.h"
#include "leveldb/options.h"
#include "leveldb/table.h"
#include "table/format.h"
#include "util/coding.h"

namespace {

constexpr int kMaxKeyBytes = 16;   // user key bytes kept in a record
constexpr int kMaxInternalKey = 24;  // 16-byte user key + 8-byte tag

struct BlockDesc {
  unsigned long long off;    // first entry byte (absolute file offset)
  unsigned int limit;        // bytes of entries, restart array excluded
  unsigned int num_restarts;
  unsigned int pad;
};

// What the compaction pipeline wants: key, the 8-byte internal tag, and a
// reference to the value instead of the value itself.
struct DRec {
  unsigned long long k0;
  unsigned long long k1;
  unsigned int seq;
  unsigned int type;
  unsigned int val_off;
  unsigned int val_len;
  unsigned int klen;
  unsigned int pad;
};

__host__ __device__ inline unsigned long long MixH(unsigned long long x) {
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDull;
  x ^= x >> 33;
  return x;
}

__host__ __device__ inline unsigned long long FoldValue(const unsigned char* p,
                                                        unsigned int n) {
  unsigned long long h = 0x9E3779B97F4A7C15ull;
  unsigned int j = 0;
  for (; j + 8 <= n; j += 8) {
    unsigned long long w;
    memcpy(&w, p + j, 8);
    h = (h ^ w) * 0x100000001B3ull;
  }
  for (; j < n; ++j) h = (h ^ p[j]) * 0x100000001B3ull;
  return h;
}

__host__ __device__ inline unsigned long long HashRec(unsigned long long i,
                                                      unsigned long long k0,
                                                      unsigned long long k1,
                                                      unsigned int seq,
                                                      unsigned int type,
                                                      unsigned long long vhash) {
  unsigned long long h = MixH(k0 * 0x9E3779B97F4A7C15ull + i);
  h ^= MixH(k1 + ((unsigned long long)seq << 32) + type);
  h ^= MixH(vhash);
  return h;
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

// One data block: rebuild every key from its restart chain and emit records.
__device__ void DecodeBlock(const unsigned char* __restrict__ raw,
                            const BlockDesc& bd, unsigned int base,
                            DRec* __restrict__ out,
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
    const unsigned long long val_off = (unsigned long long)(p - raw);
    p += vlen;
    if (out != nullptr) {
      // Internal key = user key + 8-byte little-endian (seq << 8 | type).
      const unsigned int u = klen >= 8 ? klen - 8 : 0;
      unsigned long long tag = 0;
      for (int i = 7; i >= 0; --i) {
        tag = (tag << 8) | (u + i < kMaxInternalKey ? key[u + i] : 0);
      }
      DRec r;
      r.k0 = 0;
      r.k1 = 0;
      for (unsigned int i = 0; i < u && i < 8; ++i) {
        r.k0 |= (unsigned long long)key[i] << (8 * i);
      }
      for (unsigned int i = 8; i < u; ++i) {
        r.k1 |= (unsigned long long)key[i] << (8 * (i - 8));
      }
      r.seq = (unsigned int)(tag >> 8);
      r.type = (unsigned int)(tag & 0xff);
      r.val_off = (unsigned int)val_off;
      r.val_len = vlen;
      r.klen = u;
      r.pad = 0;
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
  DecodeBlock(raw, bd[b], 0, nullptr, &n);
  counts[b] = n;
}

__global__ void DecodeAll(const unsigned char* __restrict__ raw,
                          const BlockDesc* __restrict__ bd, int nblocks,
                          const unsigned int* __restrict__ base,
                          DRec* __restrict__ out) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  DecodeBlock(raw, bd[b], base[b], out, nullptr);
}

__global__ void HashRecs(const DRec* __restrict__ r,
                         const unsigned char* __restrict__ raw, long n,
                         unsigned long long* __restrict__ out) {
  unsigned long long acc = 0;
  const long stride = (long)gridDim.x * blockDim.x;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const DRec& x = r[i];
    const unsigned long long vh = FoldValue(raw + x.val_off, x.val_len);
    acc ^= HashRec((unsigned long long)i, x.k0, x.k1, x.seq, x.type, vh);
  }
  for (int off = 16; off > 0; off >>= 1) acc ^= __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ unsigned long long ws[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) ws[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    acc = (lane < (blockDim.x + 31) / 32) ? ws[lane] : 0ull;
    for (int off = 16; off > 0; off >>= 1) acc ^= __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) atomicXor(out, acc);
  }
}

void CheckCuda(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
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

uint64_t NowMicros() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

}  // namespace  // NOLINT

int main(int argc, char** argv) {
  std::string path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--file=", 0) == 0) path = a.substr(7);
  }
  leveldb::Env* env = leveldb::Env::Default();
  if (path.empty()) {
    // Default to the largest .ldb under the db directory given by --db=.
    std::string db;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a.rfind("--db=", 0) == 0) db = a.substr(5);
    }
    if (db.empty()) {
      std::fprintf(stderr, "usage: sst_decode --file=000123.ldb | --db=dir\n");
      return 1;
    }
    std::vector<std::string> names;
    env->GetChildren(db, &names);
    uint64_t best = 0;
    for (const std::string& n : names) {
      if (n.size() < 5 || n.compare(n.size() - 4, 4, ".ldb") != 0) continue;
      const std::string full = db + "/" + n;
      uint64_t sz = 0;
      if (env->GetFileSize(full, &sz).ok() && sz > best) {
        best = sz;
        path = full;
      }
    }
    if (path.empty()) {
      std::fprintf(stderr, "no .ldb files in %s\n", db.c_str());
      return 1;
    }
  }

  leveldb::RandomAccessFile* file = nullptr;
  leveldb::Status st = env->NewRandomAccessFile(path, &file);
  if (!st.ok()) {
    std::fprintf(stderr, "%s: %s\n", path.c_str(), st.ToString().c_str());
    return 1;
  }
  uint64_t fsize = 0;
  env->GetFileSize(path, &fsize);
  std::vector<unsigned char> raw(fsize);
  {
    leveldb::Slice s;
    char* scratch = nullptr;
    st = file->Read(0, fsize, &s, scratch);
    delete[] scratch;
    if (!st.ok() || s.size() != fsize) {
      std::fprintf(stderr, "short read\n");
      return 1;
    }
    memcpy(raw.data(), s.data(), s.size());
  }
  std::printf("file %s  %llu bytes\n", path.c_str(), (unsigned long long)fsize);

  // ---- footer -> index block -> data block descriptors --------------------
  leveldb::Footer footer;
  {
    leveldb::Slice input((const char*)raw.data() + fsize - leveldb::Footer::kEncodedLength,
                         leveldb::Footer::kEncodedLength);
    if (!footer.DecodeFrom(&input).ok()) {
      std::fprintf(stderr, "bad footer\n");
      return 1;
    }
  }
  const leveldb::BlockHandle ih = footer.index_handle();
  // The index block is stored uncompressed by TableBuilder::Finish().
  const unsigned char* idx = raw.data() + ih.offset();
  std::vector<BlockDesc> blocks;
  {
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
      p += non_shared;  // separator key, unused here
      uint64_t off = 0, sz = 0;
      p = leveldb::GetVarint64Ptr(p, p + vlen, &off);
      p = leveldb::GetVarint64Ptr(p, p + vlen, &sz);
      const unsigned int brestarts = leveldb::DecodeFixed32((const char*)raw.data() + off + sz - 4);
      BlockDesc bd;
      bd.off = off;
      bd.limit = (unsigned int)(sz - 4 - 4 * brestarts);
      bd.num_restarts = brestarts;
      bd.pad = 0;
      if (raw[off + sz] != 0) {
        std::fprintf(stderr, "block at %llu is compressed, unsupported here\n",
                     (unsigned long long)off);
        return 1;
      }
      blocks.push_back(bd);
    }
  }
  std::printf("data blocks %zu\n", blocks.size());
  if (blocks.empty()) return 0;

  // ---- GPU: copy, decode, hash -------------------------------------------
  unsigned char* d_raw = nullptr;
  BlockDesc* d_bd = nullptr;
  DRec* d_rec = nullptr;
  unsigned int* d_cnt = nullptr;
  unsigned int* d_base = nullptr;
  unsigned long long* d_hash = nullptr;
  GPU_CHECK(cudaMalloc(&d_raw, fsize));
  GPU_CHECK(cudaMalloc(&d_bd, blocks.size() * sizeof(BlockDesc)));
  // A record takes at least three one-byte varints and an eight-byte tag
  // (11 bytes), so limit / 8 entries per block over-approximates the record
  // count of every block; the fixed 64-entries-per-block guess it replaces
  // could overflow for blocks made of small records.
  size_t rec_cap = 0;
  for (const BlockDesc& bd : blocks) {
    rec_cap += static_cast<size_t>(bd.limit / 8) + 1;
  }
  GPU_CHECK(cudaMalloc(&d_rec, rec_cap * sizeof(DRec)));
  GPU_CHECK(cudaMalloc(&d_cnt, blocks.size() * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_base, blocks.size() * sizeof(unsigned int)));
  GPU_CHECK(cudaMalloc(&d_hash, sizeof(unsigned long long)));

  const double h2d_ms =
      TimeMs([&] { GPU_CHECK(cudaMemcpy(d_raw, raw.data(), fsize, cudaMemcpyHostToDevice)); });
  GPU_CHECK(cudaMemcpy(d_bd, blocks.data(), blocks.size() * sizeof(BlockDesc),
                       cudaMemcpyHostToDevice));

  const int nb = (int)blocks.size();
  const int threads = 128;
  const int grid = (nb + threads - 1) / threads;
  const double count_ms =
      TimeMs([&] { CountBlocks<<<grid, threads>>>(d_raw, d_bd, nb, d_cnt); });
  CheckCuda("count");

  std::vector<unsigned int> cnt(nb, 0);
  GPU_CHECK(cudaMemcpy(cnt.data(), d_cnt, nb * sizeof(unsigned int), cudaMemcpyDeviceToHost));
  std::vector<unsigned int> base(nb, 0);
  unsigned long long total = 0;
  for (int i = 0; i < nb; ++i) {
    base[i] = (unsigned int)total;
    total += cnt[i];
  }
  std::printf("records %llu (%.1f per block)\n", total, (double)total / nb);
  GPU_CHECK(cudaMemcpy(d_base, base.data(), nb * sizeof(unsigned int),
                       cudaMemcpyHostToDevice));
  const double decode_ms = TimeMs([&] {
    DecodeAll<<<grid, threads>>>(d_raw, d_bd, nb, d_base, d_rec);
  });
  CheckCuda("decode");

  GPU_CHECK(cudaMemset(d_hash, 0, sizeof(unsigned long long)));
  const double hash_ms =
      TimeMs([&] { HashRecs<<<512, 256>>>(d_rec, d_raw, (long)total, d_hash); });
  unsigned long long gpu_hash = 0;
  GPU_CHECK(cudaMemcpy(&gpu_hash, d_hash, sizeof(gpu_hash), cudaMemcpyDeviceToHost));

  // ---- CPU reference: LevelDB's own iterator ------------------------------
  leveldb::Options options;
  leveldb::Table* table = nullptr;
  st = leveldb::Table::Open(options, file, fsize, &table);
  if (!st.ok()) {
    std::fprintf(stderr, "Table::Open: %s\n", st.ToString().c_str());
    return 1;
  }
  const uint64_t t0 = NowMicros();
  leveldb::Iterator* it = table->NewIterator(leveldb::ReadOptions());
  unsigned long long i = 0;
  unsigned long long h = 0;
  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    leveldb::ParsedInternalKey pik;
    if (!leveldb::ParseInternalKey(it->key(), &pik)) break;
    unsigned long long k0 = 0, k1 = 0;
    const leveldb::Slice uk = pik.user_key;
    const unsigned int u = (unsigned int)uk.size();
    for (unsigned int b = 0; b < u && b < 8; ++b) k0 |= (unsigned long long)(unsigned char)uk[b] << (8 * b);
    for (unsigned int b = 8; b < u; ++b) k1 |= (unsigned long long)(unsigned char)uk[b] << (8 * (b - 8));
    const unsigned long long vh =
        FoldValue((const unsigned char*)it->value().data(), (unsigned int)it->value().size());
    h ^= HashRec(i, k0, k1, pik.sequence, pik.type, vh);
    ++i;
  }
  const double cpu_ms = (NowMicros() - t0) / 1000.0;
  delete it;

  std::printf("h2d %.2f ms | count %.2f ms | decode %.2f ms | hash %.2f ms\n", h2d_ms,
              count_ms, decode_ms, hash_ms);
  std::printf("cpu reference %.2f ms (%llu records)\n", cpu_ms, i);
  std::printf("gpu %llu records, hash %016llx\n", total, gpu_hash);
  std::printf("cpu %llu records, hash %016llx\n", i, h);
  const bool ok = (total == i) && (gpu_hash == h);
  std::printf("%s\n", ok ? "MATCH" : "MISMATCH");
  if (!ok) {
    const double gpu_sec = (count_ms + decode_ms + hash_ms) / 1000.0;
    std::printf("gpu decode+hash %.2f ms (%.1f Mrec/s)\n", gpu_sec * 1000,
                total / gpu_sec / 1e6);
  }
  return ok ? 0 : 1;
}
