// GPU encoder for LevelDB table data blocks.
//
// The host plans the block boundaries exactly like BlockBuilder does
// (prefix-compressed entries, a restart every `restart_interval` entries, and
// the `CurrentSizeEstimate() >= block_size` flush rule). The device then writes
// every entry, the per-block restart array and the crc32c-masked trailer. The
// (small) index/metaindex blocks and the footer are produced on the host with
// LevelDB's own BlockBuilder/Footer so their encoding cannot drift.
//
// The caller must use a table with no filter policy (LevelDB's default).
#include "cuda/sst_encode.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <mutex>
#include <vector>
#include <thread>

#include "db/dbformat.h"
#include "leveldb/comparator.h"
#include "leveldb/options.h"
#include "leveldb/slice.h"
#include "table/block_builder.h"
#include "table/filter_block.h"
#include "table/format.h"
#include "util/coding.h"
#include "util/crc32c.h"

namespace gpuenc {
namespace {

constexpr int kKeyBytes = 24;
constexpr int kTrailerBytes = 5;

struct RecordPlanDevice {
  unsigned char* shared = nullptr;
  unsigned char* rflag = nullptr;
  unsigned int* eoff = nullptr;
  unsigned int* boff = nullptr;
  unsigned int* bsize = nullptr;
  unsigned int* bfirst = nullptr;
  unsigned int* bcount = nullptr;
  unsigned int* bnr = nullptr;
  unsigned char* first_keys = nullptr;
  unsigned char* last_keys = nullptr;
  unsigned int nblocks = 0;
};

bool CudaOk(cudaError_t e, const char* what, std::string* err) {
  if (e != cudaSuccess) {
    if (err != nullptr) {
      *err = std::string(what) + ": " + cudaGetErrorString(e);
    }
    return false;
  }
  return true;
}

double NowSec() { return static_cast<double>(clock()) / CLOCKS_PER_SEC; }

struct Crc32cTable {
  unsigned int t[256];
};

constexpr Crc32cTable MakeCrc32cTable() {
  Crc32cTable tbl{};
  for (int i = 0; i < 256; ++i) {
    unsigned int c = static_cast<unsigned int>(i);
    for (int k = 0; k < 8; ++k) {
      c = (c & 1u) ? (0x82f63b78u ^ (c >> 1)) : (c >> 1);
    }
    tbl.t[i] = c;
  }
  return tbl;
}

__device__ __constant__ Crc32cTable kCrcTable = MakeCrc32cTable();


// Host side CRC32C combination, used to precompute the fixed length shift
// matrices consumed by the parallel block trailer kernel.
unsigned int Crc32cTimes(const unsigned int* mat, unsigned int vec) {
  unsigned int sum = 0;
  while (vec != 0) {
    if ((vec & 1u) != 0) sum ^= *mat;
    vec >>= 1;
    ++mat;
  }
  return sum;
}

void Crc32cSquare(unsigned int* square, const unsigned int* mat) {
  for (int i = 0; i < 32; ++i) square[i] = Crc32cTimes(mat, mat[i]);
}

unsigned int Crc32cCombineHost(unsigned int crc1, unsigned int crc2, size_t len2) {
  if (len2 == 0) return crc1;
  unsigned int odd[32];
  unsigned int even[32];
  odd[0] = 0x82f63b78u;
  unsigned int row = 1;
  for (int i = 1; i < 32; ++i) {
    odd[i] = row;
    row <<= 1;
  }
  Crc32cSquare(even, odd);
  Crc32cSquare(odd, even);
  do {
    Crc32cSquare(even, odd);
    if ((len2 & 1u) != 0) crc1 = Crc32cTimes(even, crc1);
    len2 >>= 1;
    if (len2 == 0) break;
    Crc32cSquare(odd, even);
    if ((len2 & 1u) != 0) crc1 = Crc32cTimes(odd, crc1);
    len2 >>= 1;
  } while (len2 != 0);
  return crc1 ^ crc2;
}

// Shift a finalized CRC across 256 zero bytes. A block is split into 32
// independent 256 B chunks; lane 0 combines the chunk CRCs in order and then
// extends the remainder serially.
__constant__ unsigned int kCrcShift64[32];
__constant__ unsigned int kCrcShift256[32];
std::atomic<bool> g_crc_shift_ready{false};

bool EnsureCrcShift(std::string* err) {
  if (g_crc_shift_ready.load(std::memory_order_acquire)) return true;
  unsigned int host64[32];
  unsigned int host256[32];
  for (int bit = 0; bit < 32; ++bit) {
    host64[bit] = Crc32cCombineHost(1u << bit, 0, 64);
    host256[bit] = Crc32cCombineHost(1u << bit, 0, 256);
  }
  cudaError_t e = cudaMemcpyToSymbol(kCrcShift64, host64, sizeof(host64));
  if (e == cudaSuccess) {
    e = cudaMemcpyToSymbol(kCrcShift256, host256, sizeof(host256));
  }
  if (e != cudaSuccess) {
    if (err != nullptr) *err = std::string("crc shift: ") + cudaGetErrorString(e);
    return false;
  }
  g_crc_shift_ready.store(true, std::memory_order_release);
  return true;
}
__device__ inline unsigned int PutVarint32(unsigned char* p, unsigned int v) {
  unsigned int n = 0;
  while (v >= 128u) {
    p[n++] = static_cast<unsigned char>((v & 0x7fu) | 0x80u);
    v >>= 7;
  }
  p[n++] = static_cast<unsigned char>(v);
  return n;
}

unsigned int VarintLen32Host(unsigned int v) {
  unsigned int n = 1;
  while (v >= 128u) {
    v >>= 7;
    ++n;
  }
  return n;
}

__device__ inline unsigned int VarintLen32Device(unsigned int v) {
  unsigned int n = 1;
  while (v >= 128u) {
    v >>= 7;
    ++n;
  }
  return n;
}

__device__ inline unsigned char RecordKeyByte(const EncodeRecord& r, int i) {
  if (i < 8) return static_cast<unsigned char>(r.k0 >> (8 * i));
  if (i < 16) return static_cast<unsigned char>(r.k1 >> (8 * (i - 8)));
  const unsigned long long tag =
      (static_cast<unsigned long long>(r.seq) << 8) | r.type;
  return static_cast<unsigned char>(tag >> (8 * (i - 16)));
}

__device__ inline unsigned int RecordShared(const EncodeRecord* recs, unsigned int i) {
  if (i == 0) return 0;
  unsigned int s = 0;
  while (s < 24 && RecordKeyByte(recs[i - 1], s) == RecordKeyByte(recs[i], s)) ++s;
  return s;
}

// Plans fixed-size entry groups in parallel. Each group is sized so that the
// worst-case payload of 24-byte keys and 256-byte values stays below
// block_size; every group resets its restart array at its first entry.
__global__ void MaxValueLenKernel(const EncodeRecord* __restrict__ recs,
                                unsigned int n, unsigned int* out) {
  unsigned int m = 0;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x) {
    m = max(m, recs[i].val_len);
  }
  atomicMax(out, m);
}

__global__ void PlanFixedBlocksKernel(const EncodeRecord* __restrict__ recs,
                                      unsigned int n, unsigned int entries_per_block,
                                      int restart_interval,
                                      unsigned char* __restrict__ shared,
                                      unsigned char* __restrict__ restart_flag,
                                      unsigned int* __restrict__ entry_off,
                                      unsigned int* __restrict__ block_size_v,
                                      unsigned int* __restrict__ block_first,
                                      unsigned int* __restrict__ block_count,
                                      unsigned int* __restrict__ block_nrestarts,
                                      unsigned char* __restrict__ first_keys,
                                      unsigned char* __restrict__ last_keys) {
  const unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int first = b * entries_per_block;
  if (first >= n) return;
  const unsigned int count =
      min(entries_per_block, n - first);
  unsigned int local = 0;
  unsigned int nrestarts = 0;
  for (unsigned int k = 0; k < count; ++k) {
    const unsigned int i = first + k;
    const bool restart = (k % (unsigned int)restart_interval) == 0;
    const unsigned int sh = restart ? 0u : RecordShared(recs, i);
    shared[i] = static_cast<unsigned char>(sh);
    restart_flag[i] = restart ? 1u : 0u;
    entry_off[i] = local;
    const unsigned int vl = recs[i].val_len;
    const unsigned int sz =
        restart ? 2u + VarintLen32Device(vl) + 24u + vl
                : VarintLen32Device(sh) + VarintLen32Device(24u - sh) +
                      VarintLen32Device(vl) + (24u - sh) + vl;
    local += sz;
    if (restart) ++nrestarts;
  }
  block_size_v[b] = local + 4u * nrestarts + 4u;
  block_first[b] = first;
  block_count[b] = count;
  block_nrestarts[b] = nrestarts;
  for (int j = 0; j < 24; ++j) {
    first_keys[b * 24u + j] = RecordKeyByte(recs[first], j);
    last_keys[b * 24u + j] = RecordKeyByte(recs[first + count - 1], j);
  }
}

// One warp per entry. A thread per entry would issue a hundred-byte copy per
// lane, so a warp-wide access touches 32 unrelated cache lines; with a warp per
// entry the same copy becomes a handful of coalesced transactions.
__global__ void EncodeEntriesKernel(const unsigned char* __restrict__ ikeys,
                                    const unsigned int* __restrict__ val_off,
                                    const unsigned int* __restrict__ val_len,
                                    const unsigned char* __restrict__ shared,
                                    const unsigned char* __restrict__ restart_flag,
                                    const unsigned int* __restrict__ entry_off,
                                    const unsigned char* __restrict__ values, unsigned int n,
                                    unsigned char* __restrict__ out) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (i >= n) return;
  // Restart points store the full key (shared == 0); the plan uses the same
  // rule, so the byte offsets stay consistent with what we reserve here.
  const unsigned int sh =
      restart_flag[i] != 0 ? 0u : static_cast<unsigned int>(shared[i]);
  const unsigned int vl = val_len[i];
  unsigned char* p = out + entry_off[i];
  const unsigned int key_len = kKeyBytes - sh;
  const unsigned int h0 = VarintLen32Device(sh);
  const unsigned int h1 = VarintLen32Device(key_len);
  const unsigned int h2 = VarintLen32Device(vl);
  const unsigned int header = h0 + h1 + h2;
  if (lane == 0) {
    PutVarint32(p, sh);
  } else if (lane == 1) {
    PutVarint32(p + h0, key_len);
  } else if (lane == 2) {
    PutVarint32(p + h0 + h1, vl);
  }
  if (lane < key_len) {
    p[header + lane] = ikeys[(size_t)i * kKeyBytes + sh + lane];
  }
  const unsigned char* src = values + val_off[i];
  unsigned char* dst = p + header + key_len;
  for (unsigned int j = lane; j < vl; j += 32u) dst[j] = src[j];
}

__device__ inline void PutFixed32Device(unsigned char* p, unsigned int v) {
  p[0] = static_cast<unsigned char>(v & 0xff);
  p[1] = static_cast<unsigned char>((v >> 8) & 0xff);
  p[2] = static_cast<unsigned char>((v >> 16) & 0xff);
  p[3] = static_cast<unsigned char>((v >> 24) & 0xff);
}

// One warp per block: restart array + masked crc32c trailer. The 4 KiB fast
// path splits the block into sixteen 256 B chunks and combines their CRCs with
// precomputed shift matrices; other block sizes use the scalar path.
__device__ inline unsigned int Crc32cShared(const unsigned int* tbl,
                                            const unsigned char* p, unsigned int n,
                                            unsigned int crc) {
  unsigned int l = crc ^ 0xffffffffu;
  for (unsigned int i = 0; i < n; ++i) {
    l = tbl[(l ^ p[i]) & 0xffu] ^ (l >> 8);
  }
  return l ^ 0xffffffffu;
}

__device__ inline unsigned int Crc32cShift256(const unsigned int* mat, unsigned int crc) {
  unsigned int sum = 0;
  while (crc != 0) {
    if ((crc & 1u) != 0) sum ^= *mat;
    crc >>= 1;
    ++mat;
  }
  return sum;
}

__device__ inline unsigned int Crc32cChunk256(const unsigned int* tbl,
                                             const unsigned char* p) {
  unsigned int l0 = 0xffffffffu, l1 = 0xffffffffu;
  unsigned int l2 = 0xffffffffu, l3 = 0xffffffffu;
  #pragma unroll
  for (int i = 0; i < 64; ++i) {
    l0 = tbl[(l0 ^ p[i]) & 0xffu] ^ (l0 >> 8);
    l1 = tbl[(l1 ^ p[i + 64]) & 0xffu] ^ (l1 >> 8);
    l2 = tbl[(l2 ^ p[i + 128]) & 0xffu] ^ (l2 >> 8);
    l3 = tbl[(l3 ^ p[i + 192]) & 0xffu] ^ (l3 >> 8);
  }
  unsigned int c = Crc32cShift256(kCrcShift64, l0 ^ 0xffffffffu) ^ (l1 ^ 0xffffffffu);
  c = Crc32cShift256(kCrcShift64, c) ^ (l2 ^ 0xffffffffu);
  return Crc32cShift256(kCrcShift64, c) ^ (l3 ^ 0xffffffffu);
}

__device__ unsigned int Crc32cBlockParallel(const unsigned char* base,
                                            unsigned int size,
                                            const unsigned int* tbl,
                                            unsigned int* crcs) {
  const int lane = threadIdx.x & 31;
  const unsigned int n = size >> 8;       // full 256 B chunks, at most 32
  const unsigned int rem = size & 255u;
  unsigned int crc = 0;
  if (lane < (int)n) {
    crc = Crc32cChunk256(tbl, base + lane * 256u);
  } else if (lane == (int)n && rem != 0) {
    crc = Crc32cShared(tbl, base + n * 256u, rem, 0);
  }
  crcs[lane] = crc;
  __syncwarp();
  if (lane == 0) {
    unsigned int full = 0;
    for (unsigned int i = 0; i < n; ++i) {
      full = Crc32cShift256(kCrcShift256, full) ^ crcs[i];
    }
    if (rem != 0) full = Crc32cShared(tbl, base + n * 256u, rem, full);
    return full;
  }
  return 0;
}

__global__ void FusedEncodeKernel(const unsigned char* __restrict__ ikeys,
                                 const unsigned int* __restrict__ val_off,
                                 const unsigned int* __restrict__ val_len,
                                 const unsigned char* __restrict__ shared,
                                 const unsigned char* __restrict__ restart_flag,
                                 const unsigned int* __restrict__ entry_off,
                                 const unsigned char* __restrict__ values,
                                 const unsigned int* __restrict__ block_off,
                                 const unsigned int* __restrict__ block_size,
                                 const unsigned int* __restrict__ first_entry,
                                 const unsigned int* __restrict__ num_entries,
                                 int restart_interval, unsigned int nblocks,
                                 unsigned char* __restrict__ out) {
  extern __shared__ unsigned char blk[];
  __shared__ unsigned int tbl[256];
  __shared__ unsigned int crcs[4][32];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) tbl[i] = kCrcTable.t[i];
  __syncthreads();
  const unsigned int b = blockIdx.x;
  if (b >= nblocks) return;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int first = first_entry[b];
  const unsigned int count = num_entries[b];
  const unsigned int warps = blockDim.x >> 5;
  for (unsigned int k = warp; k < count; k += warps) {
    const unsigned int i = first + k;
    const unsigned int sh = restart_flag[i] != 0 ? 0u : static_cast<unsigned int>(shared[i]);
    const unsigned int vl = val_len[i];
    const unsigned int key_len = kKeyBytes - sh;
    const unsigned int h0 = VarintLen32Device(sh);
    const unsigned int h1 = VarintLen32Device(key_len);
    const unsigned int h2 = VarintLen32Device(vl);
    const unsigned int header = h0 + h1 + h2;
    unsigned char* p = blk + (entry_off[i] - block_off[b]);
    if (lane == 0) {
      PutVarint32(p, sh);
    } else if (lane == 1) {
      PutVarint32(p + h0, key_len);
    } else if (lane == 2) {
      PutVarint32(p + h0 + h1, vl);
    }
    if (lane < key_len) {
      p[header + lane] = ikeys[(size_t)i * kKeyBytes + sh + lane];
    }
    const unsigned char* src = values + val_off[i];
    unsigned char* dst = p + header + key_len;
    for (unsigned int j = lane; j < vl; j += 32u) dst[j] = src[j];
  }
  __syncthreads();
  const unsigned int size = block_size[b];
  const unsigned int interval = static_cast<unsigned int>(restart_interval);
  const unsigned int nrestarts = (count + interval - 1u) / interval;
  if (threadIdx.x == 0) {
    unsigned char* restarts = blk + size - 4u * (nrestarts + 1u);
    unsigned int w = 0;
    for (unsigned int k = 0; k < count; k += interval) {
      PutFixed32Device(restarts + 4u * w, entry_off[first + k] - block_off[b]);
      ++w;
    }
    PutFixed32Device(blk + size - 4u, nrestarts);
  }
  __syncthreads();
  unsigned char* dst = out + block_off[b];
  if (warp != 0 && warps > 1) {
    const unsigned int stride = (warps - 1u) * 32u;
    for (unsigned int i = (warp - 1u) * 32u + lane; i < size; i += stride) {
      dst[i] = blk[i];
    }
  } else if (warps == 1) {
    for (unsigned int i = threadIdx.x; i < size; i += blockDim.x) dst[i] = blk[i];
  }
  if (warp == 0) {
    unsigned int crc = 0;
    if (size <= 8192u) {
      crc = Crc32cBlockParallel(blk, size, tbl, crcs[0]);
    } else if (lane == 0) {
      crc = Crc32cShared(tbl, blk, size, 0);
    }
    if (lane == 0) {
      const unsigned char type = 0;
      crc = Crc32cShared(tbl, &type, 1, crc);
      const unsigned int masked = (crc >> 15) | (crc << 17);
      const unsigned int stored = masked + 0xa282ead8u;
      unsigned char* trailer = out + block_off[b] + size;
      trailer[0] = type;
      trailer[1] = static_cast<unsigned char>(stored & 0xff);
      trailer[2] = static_cast<unsigned char>((stored >> 8) & 0xff);
      trailer[3] = static_cast<unsigned char>((stored >> 16) & 0xff);
      trailer[4] = static_cast<unsigned char>((stored >> 24) & 0xff);
    }
  }
}

__global__ void EncodePlanKernel(const EncodeRecord* __restrict__ recs,
                                 const unsigned char* __restrict__ shared,
                                 const unsigned char* __restrict__ restart_flag,
                                 const unsigned int* __restrict__ entry_off,
                                 const unsigned char* __restrict__ values,
                                 const unsigned int* __restrict__ block_off,
                                 const unsigned int* __restrict__ block_size,
                                 const unsigned int* __restrict__ block_first,
                                 const unsigned int* __restrict__ block_count,
                                 const unsigned int* __restrict__ block_nrestarts,
                                 unsigned int block_base, unsigned int restart_interval,
                                 unsigned char* __restrict__ out) {
  const unsigned int b = block_base + blockIdx.x;
  const unsigned int first = block_first[b];
  const unsigned int count = block_count[b];
  const unsigned int size = block_size[b];
  const unsigned int nrestarts = block_nrestarts[b];
  const unsigned int rel = block_off[b] - block_off[block_base];
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warps = blockDim.x >> 5;
  extern __shared__ unsigned char blk[];
  __shared__ unsigned int tbl[256];
  __shared__ unsigned int crcs[4][32];
  for (unsigned int j = threadIdx.x; j < 256; j += blockDim.x) {
    tbl[j] = kCrcTable.t[j];
  }
  __syncthreads();

  for (unsigned int k = warp; k < count; k += warps) {
    const unsigned int i = first + k;
    const EncodeRecord r = recs[i];
    const unsigned int sh = restart_flag[i] != 0 ? 0u : shared[i];
    const unsigned int vl = r.val_len;
    unsigned char* p = blk + entry_off[i];
    const unsigned int key_len = kKeyBytes - sh;
    const unsigned int h0 = VarintLen32Device(sh);
    const unsigned int h1 = VarintLen32Device(key_len);
    const unsigned int h2 = VarintLen32Device(vl);
    const unsigned int header = h0 + h1 + h2;
    if (lane == 0) {
      PutVarint32(p, sh);
    } else if (lane == 1) {
      PutVarint32(p + h0, key_len);
    } else if (lane == 2) {
      PutVarint32(p + h0 + h1, vl);
    }
    for (unsigned int j = lane; j < key_len; j += 32) {
      p[header + j] = RecordKeyByte(r, sh + j);
    }
    for (unsigned int j = lane; j < vl; j += 32) {
      p[header + key_len + j] = values[r.val_off + j];
    }
  }
  __syncthreads();
  for (unsigned int k = warp; k < nrestarts; k += warps) {
    const unsigned int i = first + k * (unsigned int)restart_interval;
    if (lane == 0) {
      PutFixed32Device(blk + size - 4u - 4u * nrestarts + 4u * k,
                       entry_off[i]);
    }
  }
  if (threadIdx.x == 0) PutFixed32Device(blk + size - 4u, nrestarts);
  __syncthreads();
  if (warp == 0) {
    unsigned int crc = size <= 8192u
                           ? Crc32cBlockParallel(blk, size, tbl, crcs[0])
                           : Crc32cShared(tbl, blk, size, 0);
    const unsigned char type = 0;
    crc = Crc32cShared(tbl, &type, 1, crc);
    const unsigned int masked = (crc >> 15) | (crc << 17);
    const unsigned int stored = masked + 0xa282ead8u;
    unsigned char* trailer = out + rel + size;
    trailer[0] = type;
    trailer[1] = static_cast<unsigned char>(stored & 0xff);
    trailer[2] = static_cast<unsigned char>((stored >> 8) & 0xff);
    trailer[3] = static_cast<unsigned char>((stored >> 16) & 0xff);
    trailer[4] = static_cast<unsigned char>((stored >> 24) & 0xff);
  }
  if (warps == 1) {
    for (unsigned int i = threadIdx.x; i < size; i += blockDim.x) out[rel + i] = blk[i];
  } else if (warp != 0) {
    for (unsigned int i = threadIdx.x - 32u; i < size; i += blockDim.x - 32u) {
      out[rel + i] = blk[i];
    }
  }
}

__global__ void BlockTrailerKernel(const unsigned int* __restrict__ block_off,
                                   const unsigned int* __restrict__ block_size,
                                   const unsigned int* __restrict__ first_entry,
                                   const unsigned int* __restrict__ num_entries,
                                   const unsigned int* __restrict__ entry_off,
                                   int restart_interval, unsigned int nblocks,
                                   unsigned char* __restrict__ out) {
  __shared__ unsigned int tbl[256];
  __shared__ unsigned int crcs[8][32];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) tbl[i] = kCrcTable.t[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const unsigned int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (b >= nblocks) return;
  const unsigned int interval = (unsigned int)restart_interval;
  unsigned char* base = out + block_off[b];
  const unsigned int size = block_size[b];
  const unsigned int nrestarts = (num_entries[b] + interval - 1) / interval;
  unsigned char* restarts = base + size - 4u * (nrestarts + 1u);
  if (lane == 0) {
    unsigned int w = 0;
    for (unsigned int k = 0; k < num_entries[b]; k += interval) {
      PutFixed32Device(restarts + 4u * w, entry_off[first_entry[b] + k] - block_off[b]);
      ++w;
    }
    PutFixed32Device(base + size - 4u, nrestarts);
  }
  // The restart array and the restart count are read by the CRC below, which
  // may run in the same warp; make the writes visible before the read.
  __syncwarp();

  // LevelDB stores Mask(Extend(Value(contents), type, 1)) little endian.
  const unsigned char type = 0;  // kNoCompression
  unsigned int crc;
  if (size <= 8192u) {
    crc = Crc32cBlockParallel(base, size, tbl, crcs[warp]);
  } else if (lane == 0) {
    crc = Crc32cShared(tbl, base, size, 0);
  } else {
    crc = 0;
  }
  if (lane == 0) {
    crc = Crc32cShared(tbl, &type, 1, crc);
    const unsigned int masked = (crc >> 15) | (crc << 17);
    const unsigned int stored = masked + 0xa282ead8u;
    unsigned char* trailer = out + block_off[b] + size;
    trailer[0] = type;
    trailer[1] = static_cast<unsigned char>(stored & 0xff);
    trailer[2] = static_cast<unsigned char>((stored >> 8) & 0xff);
    trailer[3] = static_cast<unsigned char>((stored >> 16) & 0xff);
    trailer[4] = static_cast<unsigned char>((stored >> 24) & 0xff);
  }
}
// InternalKeyComparator's separator rules, reused verbatim through LevelDB.
void FindShortestSeparatorInternal(std::string* start, const leveldb::Slice& limit) {
  leveldb::InternalKeyComparator cmp(leveldb::BytewiseComparator());
  cmp.FindShortestSeparator(start, limit);
}

void FindShortSuccessorInternal(std::string* key) {
  leveldb::InternalKeyComparator cmp(leveldb::BytewiseComparator());
  cmp.FindShortSuccessor(key);
}

}  // namespace

namespace {

// Serializes the encode pipeline across databases and compaction threads: the
// scratch buffers, CRC tables and staged output slots below are process wide
// and are not reentrant. std::mutex is not recursive, so only the public entry
// points take it and the helpers below must not.
std::mutex g_encode_mu;

// Device buffers reused across calls. Keeping the buffers alive avoids a
// cudaMalloc/cudaFree pair per output file, which dominates the encode time
// when a compaction produces many small files.
struct Scratch {
  void* ptr[12] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  size_t cap[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  void* Get(int slot, size_t bytes, std::string* err) {
    if (cap[slot] >= bytes && ptr[slot] != nullptr) return ptr[slot];
    cudaFree(ptr[slot]);
    ptr[slot] = nullptr;
    cap[slot] = 0;
    void* p = nullptr;
    if (!CudaOk(cudaMalloc(&p, bytes), "malloc scratch", err)) return nullptr;
    ptr[slot] = p;
    cap[slot] = bytes;
    return p;
  }
};

Scratch g_scratch;

}  // namespace

namespace {

namespace {

// Pinned staging slots for encoded files. The writer thread returns a slot with
// ReleaseStaged() once the bytes reach the disk, so an encoded file never passes
// through a second copy into a std::vector.
constexpr int kStagedSlots = 8;

struct StagedSlot {
  unsigned char* data = nullptr;
  size_t cap = 0;
  bool busy = false;
};

StagedSlot g_slots[kStagedSlots];
std::mutex g_slot_mu;
std::condition_variable g_slot_cv;

int AcquireSlot() {
  std::unique_lock<std::mutex> lock(g_slot_mu);
  for (;;) {
    for (int i = 0; i < kStagedSlots; ++i) {
      if (!g_slots[i].busy) {
        g_slots[i].busy = true;
        return i;
      }
    }
    g_slot_cv.wait(lock);
  }
}

unsigned char* EnsureSlot(int slot, size_t bytes, std::string* err) {
  StagedSlot& s = g_slots[slot];
  if (s.data != nullptr && s.cap >= bytes) return s.data;
  if (s.data != nullptr) cudaFreeHost(s.data);
  // cudaHostAlloc pins pages and costs milliseconds per call; keep headroom so
  // the slot is reallocated rarely.
  const size_t want = bytes + bytes / 2 + (1u << 20);
  void* p = nullptr;
  if (!CudaOk(cudaHostAlloc(&p, want, cudaHostAllocDefault), "staged slot", err)) {
    s.data = nullptr;
    s.cap = 0;
    return nullptr;
  }
  s.data = static_cast<unsigned char*>(p);
  s.cap = want;
  return s.data;
}

}  // namespace

// Shared implementation. When `device_values` is not null the value bytes are
// read straight from that device buffer and `values` is unused.
bool GpuEncodeTableImpl(const unsigned char* ikeys, unsigned int n,
                        const unsigned int* val_off,
                        const unsigned int* val_len,
                        const unsigned char* values, size_t values_bytes,
                        const void* device_values, int block_size,
                        int restart_interval, std::vector<unsigned char>* file_bytes,
                        unsigned char* host_out, int staged_slot,
                        EncodeStats* stats, std::string* err,
                        const leveldb::FilterPolicy* filter) {
  if (n == 0) {
    if (err != nullptr) *err = "no entries";
    return false;
  }
  if (block_size < 64) block_size = 64;
  if (restart_interval < 1) restart_interval = 1;
  const double t0 = NowSec();

  // ---- host plan: entry sizes, block boundaries, file offsets -------------
  // Prefix lengths and entry sizes do not depend on the block boundaries, so
  // they are computed in parallel; the boundary loop below only adds the sizes
  // and picks between the restart and the prefix-compressed form.
  // The plan arrays are reused across calls: a fresh vector of this size costs
  // a page fault per 4 KiB, which is comparable to the work itself.
  static thread_local std::vector<unsigned char> shared_buf;
  static thread_local std::vector<unsigned int> size_buf;
  static thread_local std::vector<unsigned char> restart_buf;
  static thread_local std::vector<unsigned int> entry_buf;
  if (shared_buf.size() < n) shared_buf.resize(n);
  if (size_buf.size() < n) size_buf.resize(n);
  if (restart_buf.size() < n) restart_buf.resize(n);
  if (entry_buf.size() < n) entry_buf.resize(n);
  unsigned char* const shared = shared_buf.data();
  unsigned int* const size_shared = size_buf.data();
  {
    const int kThreads = 8;
    auto fill_range = [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i) {
        unsigned int s = 0;
        if (i > 0) {
          const unsigned char* a = ikeys + (i - 1) * kKeyBytes;
          const unsigned char* b = ikeys + i * kKeyBytes;
          while (s < kKeyBytes && a[s] == b[s]) ++s;
        }
        shared[i] = static_cast<unsigned char>(s);
        const unsigned int vl = val_len[i];
        // Varint of the key lengths: 0 encodes in 1 byte, 24 in 1 byte.
        size_shared[i] = VarintLen32Host(s) + VarintLen32Host(kKeyBytes - s) +
                         VarintLen32Host(vl) + (kKeyBytes - s) + vl;
      }
    };
    std::vector<std::thread> workers;
    const size_t chunk = (n + kThreads - 1) / kThreads;
    for (int t = 1; t < kThreads; ++t) {
      const size_t begin = std::min<size_t>(n, t * chunk);
      const size_t end = std::min<size_t>(n, begin + chunk);
      if (begin < end) workers.emplace_back(fill_range, begin, end);
    }
    fill_range(0, std::min<size_t>(n, chunk));
    for (auto& w : workers) w.join();
  }

  unsigned char* const restart_flag = restart_buf.data();
  unsigned int* const entry_off = entry_buf.data();
  std::memset(restart_flag, 0, n);
  std::vector<unsigned int> block_off;
  std::vector<unsigned int> block_size_v;
  std::vector<unsigned int> block_first;
  std::vector<unsigned int> block_count;
  unsigned int file_off = 0;
  unsigned int i = 0;
  while (i < n) {
    const unsigned int first = i;
    unsigned int buffer = 0;
    unsigned int nrestarts = 0;
    while (i < n) {
      const unsigned int k = i - first;
      const bool restart = (k % (unsigned int)restart_interval) == 0;
      restart_flag[i] = restart ? 1 : 0;
      const unsigned int vl = val_len[i];
      // A restart entry stores the full key: one byte for the zero prefix, one
      // for the 24 byte key length, then the key and the value.
      const unsigned int sz =
          restart ? 2u + VarintLen32Host(vl) + kKeyBytes + vl : size_shared[i];
      entry_off[i] = file_off + buffer;
      buffer += sz;
      if (restart) ++nrestarts;
      ++i;
      // TableBuilder::Add flushes once the estimate reaches block_size.
      if (buffer + nrestarts * 4 + 4 >= (unsigned int)block_size) break;
    }
    // The payload also carries the restart array and its count.
    const unsigned int payload = buffer + 4u * nrestarts + 4u;
    block_off.push_back(file_off);
    block_size_v.push_back(payload);
    block_first.push_back(first);
    block_count.push_back(i - first);
    file_off += payload + kTrailerBytes;
  }
  unsigned int max_block = 0;
  for (size_t i = 0; i < block_size_v.size(); ++i) {
    if (block_size_v[i] > max_block) max_block = block_size_v[i];
  }
  const unsigned int nblocks = static_cast<unsigned int>(block_off.size());
  const double t_plan = NowSec() - t0;
  const bool dbg = std::getenv("GPUENC_DEBUG") != nullptr;
  double t_mark = NowSec();

  // ---- index / metaindex / footer on the host ----------------------------
  leveldb::Options options;
  options.block_size = block_size;
  options.block_restart_interval = restart_interval;

  // The filter block has to follow TableBuilder exactly: one key per entry in
  // the order the entries were added, and a StartBlock call after each data
  // block with the offset that follows it.
  std::vector<unsigned char> filter_bytes;
  if (filter != nullptr) {
    leveldb::FilterBlockBuilder fb(filter);
    fb.StartBlock(0);
    for (unsigned int b = 0; b < nblocks; ++b) {
      const unsigned int first = block_first[b];
      const unsigned int last = first + block_count[b];
      for (unsigned int i = first; i < last; ++i) {
        fb.AddKey(leveldb::Slice(reinterpret_cast<const char*>(ikeys) +
                                     static_cast<size_t>(i) * kKeyBytes,
                                 kKeyBytes));
      }
      fb.StartBlock(block_off[b] + block_size_v[b] + kTrailerBytes);
    }
    leveldb::Slice raw = fb.Finish();
    filter_bytes.assign(raw.data(), raw.data() + raw.size());
  }

  std::vector<unsigned char> index_bytes;
  {
    // TableBuilder gives the index block its own options with restart
    // interval 1 (see table/table_builder.cc).
    leveldb::Options index_options = options;
    index_options.block_restart_interval = 1;
    leveldb::BlockBuilder index_block(&index_options);
    for (unsigned int b = 0; b < nblocks; ++b) {
      const unsigned int last = block_first[b] + block_count[b] - 1;
      std::string sep(reinterpret_cast<const char*>(ikeys + (size_t)last * kKeyBytes),
                      kKeyBytes);
      if (b + 1 < nblocks) {
        const unsigned int next = block_first[b + 1];
        leveldb::Slice limit(
            reinterpret_cast<const char*>(ikeys + (size_t)next * kKeyBytes),
            kKeyBytes);
        FindShortestSeparatorInternal(&sep, limit);
      } else {
        FindShortSuccessorInternal(&sep);
      }
      std::string handle;
      leveldb::BlockHandle bh;
      bh.set_offset(block_off[b]);
      bh.set_size(block_size_v[b]);
      bh.EncodeTo(&handle);
      index_block.Add(sep, handle);
    }
    leveldb::Slice raw = index_block.Finish();
    index_bytes.assign(raw.data(), raw.data() + raw.size());
  }

  const unsigned int filter_size = static_cast<unsigned int>(filter_bytes.size());
  const unsigned int meta_off = file_off + (filter != nullptr ? filter_size + kTrailerBytes : 0);
  std::vector<unsigned char> meta_bytes;
  {
    leveldb::BlockBuilder meta(&options);
    if (filter != nullptr) {
      std::string key = "filter.";
      key.append(filter->Name());
      std::string handle;
      leveldb::BlockHandle bh;
      bh.set_offset(file_off);
      bh.set_size(filter_size);
      bh.EncodeTo(&handle);
      meta.Add(key, handle);
    }
    leveldb::Slice raw = meta.Finish();
    meta_bytes.assign(raw.data(), raw.data() + raw.size());
  }

  auto append_with_trailer = [](const std::vector<unsigned char>& payload,
                                std::vector<unsigned char>* dst) {
    dst->insert(dst->end(), payload.begin(), payload.end());
    dst->push_back(0);  // kNoCompression
    unsigned int crc = leveldb::crc32c::Value(
        reinterpret_cast<const char*>(payload.data()), payload.size());
    const char type = 0;
    crc = leveldb::crc32c::Extend(crc, &type, 1);
    const unsigned int masked = leveldb::crc32c::Mask(crc);
    for (int k = 0; k < 4; ++k) {
      dst->push_back(static_cast<unsigned char>((masked >> (8 * k)) & 0xff));
    }
  };

  double t_index = NowSec() - t_mark;
  if (dbg) std::fprintf(stderr, "[enc] index host %.2f ms\n", t_index * 1000);
  t_mark = NowSec();
  const unsigned int meta_size = static_cast<unsigned int>(meta_bytes.size());
  const unsigned int index_off = meta_off + meta_size + kTrailerBytes;
  const unsigned int index_size = static_cast<unsigned int>(index_bytes.size());
  const unsigned int footer_off = index_off + index_size + kTrailerBytes;
  const size_t total_bytes = (size_t)footer_off + 48;

  t_index += NowSec() - t_mark;
  t_mark = NowSec();
  // ---- device: entries + restart arrays + trailers ------------------------
  unsigned char* d_ikeys = nullptr;
  const unsigned char* d_values = nullptr;
  unsigned char* d_shared = nullptr;
  unsigned char* d_rflag = nullptr;
  unsigned int* d_voff = nullptr;
  unsigned int* d_vlen = nullptr;
  unsigned int* d_eoff = nullptr;
  unsigned char* d_out = nullptr;
  unsigned int* d_boff = nullptr;
  unsigned int* d_bsize = nullptr;
  unsigned int* d_bfirst = nullptr;
  unsigned int* d_bcount = nullptr;
  d_ikeys = static_cast<unsigned char*>(g_scratch.Get(0, (size_t)n * kKeyBytes, err));
  d_values = device_values != nullptr
                 ? static_cast<const unsigned char*>(device_values)
                 : static_cast<const unsigned char*>(
                       g_scratch.Get(1, values_bytes, err));
  d_shared = static_cast<unsigned char*>(g_scratch.Get(2, n, err));
  d_rflag = static_cast<unsigned char*>(g_scratch.Get(3, n, err));
  d_voff = static_cast<unsigned int*>(
      g_scratch.Get(4, n * sizeof(unsigned int), err));
  d_vlen = static_cast<unsigned int*>(
      g_scratch.Get(5, n * sizeof(unsigned int), err));
  d_eoff = static_cast<unsigned int*>(
      g_scratch.Get(6, n * sizeof(unsigned int), err));
  d_out = static_cast<unsigned char*>(g_scratch.Get(7, file_off, err));
  d_boff = static_cast<unsigned int*>(
      g_scratch.Get(8, nblocks * sizeof(unsigned int), err));
  d_bsize = static_cast<unsigned int*>(
      g_scratch.Get(9, nblocks * sizeof(unsigned int), err));
  d_bfirst = static_cast<unsigned int*>(
      g_scratch.Get(10, nblocks * sizeof(unsigned int), err));
  d_bcount = static_cast<unsigned int*>(
      g_scratch.Get(11, nblocks * sizeof(unsigned int), err));
  bool ok = d_ikeys != nullptr && d_values != nullptr && d_shared != nullptr &&
            d_rflag != nullptr && d_voff != nullptr && d_vlen != nullptr &&
            d_eoff != nullptr && d_out != nullptr && d_boff != nullptr &&
            d_bsize != nullptr && d_bfirst != nullptr && d_bcount != nullptr;
  if (ok) {
    ok = CudaOk(cudaMemcpy(d_ikeys, ikeys, (size_t)n * kKeyBytes,
                           cudaMemcpyHostToDevice),
                "h2d ikeys", err) &&
         (device_values != nullptr ||
          CudaOk(cudaMemcpy(const_cast<unsigned char*>(d_values), values, values_bytes,
                            cudaMemcpyHostToDevice),
                 "h2d values", err)) &&
         CudaOk(cudaMemcpy(d_shared, shared, n, cudaMemcpyHostToDevice), "h2d shared",
                err) &&
         CudaOk(cudaMemcpy(d_rflag, restart_flag, n, cudaMemcpyHostToDevice),
                "h2d rflag", err) &&
         CudaOk(cudaMemcpy(d_voff, val_off, n * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d voff", err) &&
         CudaOk(cudaMemcpy(d_vlen, val_len, n * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d vlen", err) &&
         CudaOk(cudaMemcpy(d_eoff, entry_off, n * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d eoff", err) &&
         CudaOk(cudaMemcpy(d_boff, block_off.data(), nblocks * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d boff", err) &&
         CudaOk(cudaMemcpy(d_bsize, block_size_v.data(), nblocks * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d bsize", err) &&
         CudaOk(cudaMemcpy(d_bfirst, block_first.data(), nblocks * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d bfirst", err) &&
         CudaOk(cudaMemcpy(d_bcount, block_count.data(), nblocks * sizeof(unsigned int),
                           cudaMemcpyHostToDevice),
                "h2d bcount", err);
  }

  const double t_alloc = NowSec() - t_mark;
  if (dbg) std::fprintf(stderr, "[enc] alloc+upload %.2f ms\n", t_alloc * 1000);
  t_mark = NowSec();
  double t_enc = 0;
  double t_crc = 0;
  if (ok) {
    const int threads = 256;
    // One warp per entry: 32 lanes per entry means eight entries per 256 threads.
    const int grid = static_cast<int>((n * 32u + threads - 1) / threads);
    const double g0 = NowSec();
    cudaEvent_t ev0, ev1;
    if (dbg) {
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      cudaEventRecord(ev0);
    }
    // Fused writing needs one dynamic shared buffer per data block. Keep the
    // original two-kernel path for unusually large blocks.
    const bool fused = std::getenv("LEVELDB_GPU_NO_FUSED") == nullptr && max_block <= 48u * 1024u;
    if (fused) {
      int fused_threads = 128;
      if (const char* e = std::getenv("LEVELDB_GPU_FUSED_THREADS")) {
        const int v = std::atoi(e);
        if (v >= 32 && v <= 256 && (v & 31) == 0) fused_threads = v;
      }
      if (!EnsureCrcShift(err)) ok = false;
      if (ok) FusedEncodeKernel<<<nblocks, fused_threads, max_block>>>(
          d_ikeys, d_voff, d_vlen, d_shared, d_rflag, d_eoff, d_values,
          d_boff, d_bsize, d_bfirst, d_bcount, restart_interval, nblocks, d_out);
    } else {
      EncodeEntriesKernel<<<grid, threads>>>(d_ikeys, d_voff, d_vlen, d_shared, d_rflag,
                                             d_eoff, d_values, n, d_out);
    }
    const double g1 = NowSec();
    if (!fused) {
      if (!EnsureCrcShift(err)) {
        ok = false;
      } else {
        BlockTrailerKernel<<<(nblocks * 32u + 255) / 256, 256>>>(
            d_boff, d_bsize, d_bfirst, d_bcount, d_eoff, restart_interval, nblocks, d_out);
      }
    }
    const double g2 = NowSec();
    if (dbg) {
      cudaEventRecord(ev1);
      cudaEventSynchronize(ev1);
      float ms = 0;
      cudaEventElapsedTime(&ms, ev0, ev1);
      std::fprintf(stderr, "[enc] gpu kernels %.2f ms (%u entries, %u blocks, %.1f GB/s)\n", ms,
                   n, nblocks, (double)n / (ms * 1e6));
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }
    t_enc = g1 - g0;
    t_crc = g2 - g1;
    ok = CudaOk(cudaGetLastError(), "encode kernel", err);
  }

  if (dbg) std::fprintf(stderr, "[enc] kernels %.2f ms\n", (NowSec() - t_mark) * 1000);
  t_mark = NowSec();
  unsigned char* host = host_out;
  if (ok && staged_slot >= 0) {
    host = EnsureSlot(staged_slot, total_bytes, err);
    ok = host != nullptr;
  }
  if (ok && host == nullptr) {
    file_bytes->resize(total_bytes);
    host = file_bytes->data();
  }
  if (ok) {
    ok = CudaOk(cudaMemcpy(host, d_out, file_off, cudaMemcpyDeviceToHost), "d2h data", err);
  }
  const double t_d2h = NowSec() - t_mark;
  if (dbg) std::fprintf(stderr, "[enc] copy %.2f ms (%zu bytes, %.1f GB/s)\n", t_d2h * 1000,
                        (size_t)file_off, file_off / (t_d2h * 1e9));
  t_mark = NowSec();
  if (!ok) return false;

  const double t_free = NowSec() - t_mark;
  if (dbg) std::fprintf(stderr, "[enc] free %.2f ms\n", t_free * 1000);
  t_mark = NowSec();
  // ---- tail: metaindex, index, footer ------------------------------------
  std::vector<unsigned char> tail;
  if (filter != nullptr) append_with_trailer(filter_bytes, &tail);
  append_with_trailer(meta_bytes, &tail);
  append_with_trailer(index_bytes, &tail);
  leveldb::Footer footer;
  leveldb::BlockHandle meta_handle;
  meta_handle.set_offset(meta_off);
  meta_handle.set_size(meta_size);
  leveldb::BlockHandle index_handle;
  index_handle.set_offset(index_off);
  index_handle.set_size(index_size);
  footer.set_metaindex_handle(meta_handle);
  footer.set_index_handle(index_handle);
  std::string footer_bytes;
  footer.EncodeTo(&footer_bytes);
  tail.insert(tail.end(), footer_bytes.begin(), footer_bytes.end());
  // The tail starts with the filter block (when present), so it is written at
  // the end of the data region, not at the metaindex offset.
  std::memcpy(host + file_off, tail.data(), tail.size());

  if (stats != nullptr) {
    const double t_end = NowSec();
    stats->plan_ms = t_plan * 1000.0;
    stats->index_ms = t_index * 1000.0;
    stats->alloc_ms = t_alloc * 1000.0;
    stats->encode_ms = t_enc * 1000.0;
    stats->crc_ms = t_crc * 1000.0;
    stats->d2h_ms = t_d2h * 1000.0;
    stats->free_ms = t_free * 1000.0;
    stats->tail_ms = (t_end - t_mark) * 1000.0;
    stats->total_ms = (t_end - t0) * 1000.0;
    stats->file_bytes = total_bytes;
    stats->data_blocks = nblocks;
  }
  return true;
}

}  // namespace

bool GpuEncodeTable(const std::vector<unsigned char>& ikeys,
                    const std::vector<unsigned int>& val_off,
                    const std::vector<unsigned int>& val_len,
                    const std::vector<unsigned char>& values, int block_size,
                    int restart_interval, std::vector<unsigned char>* file_bytes,
                    EncodeStats* stats, std::string* err,
                    const leveldb::FilterPolicy* filter) {
  std::lock_guard<std::mutex> lock(g_encode_mu);
  return GpuEncodeTableImpl(ikeys.data(), static_cast<unsigned int>(val_len.size()),
                            val_off.data(), val_len.data(), values.data(),
                            values.size(), nullptr, block_size, restart_interval,
                            file_bytes, nullptr, -1, stats, err, filter);
}

bool GpuEncodeTableDevice(const std::vector<unsigned char>& ikeys,
                          const std::vector<unsigned int>& val_off,
                          const std::vector<unsigned int>& val_len,
                          const void* device_values, int block_size,
                          int restart_interval, std::vector<unsigned char>* file_bytes,
                          EncodeStats* stats, std::string* err,
                          const leveldb::FilterPolicy* filter) {
  std::lock_guard<std::mutex> lock(g_encode_mu);
  return GpuEncodeTableImpl(ikeys.data(), static_cast<unsigned int>(val_len.size()),
                            val_off.data(), val_len.data(), nullptr, 0,
                            device_values, block_size, restart_interval, file_bytes,
                            nullptr, -1, stats, err, filter);
}

bool BuildRecordPlan(const void* device_records, unsigned int n, int block_size,
                     int restart_interval, RecordPlan* plan, std::string* err) {
  plan->blocks.clear();
  plan->max_block = 0;
  plan->file_bytes = 0;
  plan->device = nullptr;
  if (n == 0) {
    if (err != nullptr) *err = "no records";
    return false;
  }
  if (block_size < 64) block_size = 64;
  if (restart_interval < 1) restart_interval = 1;
  unsigned int* d_max_value = nullptr;
  if (!CudaOk(cudaMalloc(&d_max_value, sizeof(unsigned int)),
              "plan max value alloc", err) ||
      !CudaOk(cudaMemset(d_max_value, 0, sizeof(unsigned int)),
              "plan max value clear", err)) {
    cudaFree(d_max_value);
    return false;
  }
  MaxValueLenKernel<<<32, 128>>>(
      static_cast<const EncodeRecord*>(device_records), n, d_max_value);
  unsigned int max_value = 0;
  const bool max_ok =
      CudaOk(cudaGetLastError(), "plan max value kernel", err) &&
      CudaOk(cudaMemcpy(&max_value, d_max_value, sizeof(unsigned int),
                        cudaMemcpyDeviceToHost), "plan max value copy", err);
  cudaFree(d_max_value);
  if (!max_ok) return false;
  if (max_value + 64u > static_cast<unsigned int>(block_size)) {
    if (err != nullptr) *err = "record value exceeds block size";
    return false;
  }
  // 24-byte key, value bytes, varints and one restart entry bound one entry.
  const unsigned int entry_bytes = 24u + max_value + 20u;
  const unsigned int entries_per_block =
      std::max(1u, static_cast<unsigned int>(block_size - 64) / entry_bytes);
  const unsigned int nblocks =
      (n + entries_per_block - 1u) / entries_per_block;
  RecordPlanDevice* d = new RecordPlanDevice;
  d->nblocks = nblocks;
  plan->device = d;
  bool ok = CudaOk(cudaMalloc(&d->shared, n), "plan shared alloc", err) &&
            CudaOk(cudaMalloc(&d->rflag, n), "plan rflag alloc", err) &&
            CudaOk(cudaMalloc(&d->eoff, (size_t)n * sizeof(unsigned int)),
                    "plan eoff alloc", err) &&
            CudaOk(cudaMalloc(&d->boff, (size_t)nblocks * sizeof(unsigned int)),
                    "plan boff alloc", err) &&
            CudaOk(cudaMalloc(&d->bsize, (size_t)nblocks * sizeof(unsigned int)),
                    "plan bsize alloc", err) &&
            CudaOk(cudaMalloc(&d->bfirst, (size_t)nblocks * sizeof(unsigned int)),
                    "plan bfirst alloc", err) &&
            CudaOk(cudaMalloc(&d->bcount, (size_t)nblocks * sizeof(unsigned int)),
                    "plan bcount alloc", err) &&
            CudaOk(cudaMalloc(&d->bnr, (size_t)nblocks * sizeof(unsigned int)),
                    "plan bnr alloc", err) &&
            CudaOk(cudaMalloc(&d->first_keys, (size_t)nblocks * 24),
                    "plan first keys alloc", err) &&
            CudaOk(cudaMalloc(&d->last_keys, (size_t)nblocks * 24),
                    "plan last keys alloc", err);
  if (!ok) {
    ReleaseRecordPlan(plan);
    return false;
  }
  PlanFixedBlocksKernel<<<(nblocks + 127u) / 128u, 128>>>(
      static_cast<const EncodeRecord*>(device_records), n, entries_per_block,
      restart_interval, d->shared, d->rflag, d->eoff, d->bsize, d->bfirst,
      d->bcount, d->bnr, d->first_keys, d->last_keys);
  std::vector<unsigned int> bsize(nblocks), bfirst(nblocks), bcount(nblocks),
      bnr(nblocks);
  std::vector<unsigned char> fkeys((size_t)nblocks * 24), lkeys((size_t)nblocks * 24);
  ok = CudaOk(cudaGetLastError(), "plan blocks", err) &&
       CudaOk(cudaMemcpy(bsize.data(), d->bsize, (size_t)nblocks * 4,
                         cudaMemcpyDeviceToHost), "plan bsize copy", err) &&
       CudaOk(cudaMemcpy(bfirst.data(), d->bfirst, (size_t)nblocks * 4,
                         cudaMemcpyDeviceToHost), "plan bfirst copy", err) &&
       CudaOk(cudaMemcpy(bcount.data(), d->bcount, (size_t)nblocks * 4,
                         cudaMemcpyDeviceToHost), "plan bcount copy", err) &&
       CudaOk(cudaMemcpy(bnr.data(), d->bnr, (size_t)nblocks * 4,
                         cudaMemcpyDeviceToHost), "plan bnr copy", err) &&
       CudaOk(cudaMemcpy(fkeys.data(), d->first_keys, (size_t)nblocks * 24,
                         cudaMemcpyDeviceToHost), "plan first keys copy", err) &&
       CudaOk(cudaMemcpy(lkeys.data(), d->last_keys, (size_t)nblocks * 24,
                         cudaMemcpyDeviceToHost), "plan last keys copy", err);
  if (!ok) {
    ReleaseRecordPlan(plan);
    return false;
  }
  std::vector<unsigned int> boff(nblocks);
  unsigned int file_off = 0;
  plan->blocks.reserve(nblocks);
  for (unsigned int b = 0; b < nblocks; ++b) {
    RecordBlock rb;
    rb.first = bfirst[b];
    rb.count = bcount[b];
    rb.off = file_off;
    rb.size = bsize[b];
    rb.nrestarts = bnr[b];
    rb.first_key.assign(reinterpret_cast<const char*>(fkeys.data() + (size_t)b * 24), 24);
    rb.last_key.assign(reinterpret_cast<const char*>(lkeys.data() + (size_t)b * 24), 24);
    if (rb.size > static_cast<unsigned int>(block_size)) {
      if (err != nullptr) *err = "record block exceeds block size";
      ReleaseRecordPlan(plan);
      return false;
    }
    boff[b] = file_off;
    file_off += rb.size + kTrailerBytes;
    if (rb.size > plan->max_block) plan->max_block = rb.size;
    plan->blocks.push_back(std::move(rb));
  }
  ok = CudaOk(cudaMemcpy(d->boff, boff.data(), (size_t)nblocks * 4,
                         cudaMemcpyHostToDevice), "plan boff upload", err);
  if (!ok) {
    ReleaseRecordPlan(plan);
    return false;
  }
  plan->file_bytes = file_off;
  return true;
}

void ReleaseRecordPlan(RecordPlan* plan) {
  if (plan == nullptr) return;
  RecordPlanDevice* d = static_cast<RecordPlanDevice*>(plan->device);
  if (d != nullptr) {
    cudaFree(d->shared);
    cudaFree(d->rflag);
    cudaFree(d->eoff);
    cudaFree(d->boff);
    cudaFree(d->bsize);
    cudaFree(d->bfirst);
    cudaFree(d->bcount);
    cudaFree(d->bnr);
    cudaFree(d->first_keys);
    cudaFree(d->last_keys);
    delete d;
  }
  plan->device = nullptr;
  plan->blocks.clear();
}

bool GpuEncodeTableFromPlan(const RecordPlan& plan, unsigned int block_begin,
                            unsigned int block_end, const void* device_records,
                            const void* device_values, int restart_interval,
                            unsigned char** data, size_t* bytes, int* slot,
                            EncodeStats* stats, std::string* err) {
  std::lock_guard<std::mutex> lock(g_encode_mu);
  if (block_begin >= block_end || block_end > plan.blocks.size()) {
    if (err != nullptr) *err = "invalid block range";
    return false;
  }
  if (restart_interval < 1) restart_interval = 1;
  RecordPlanDevice* d = static_cast<RecordPlanDevice*>(plan.device);
  if (d == nullptr) {
    if (err != nullptr) *err = "record plan not built";
    return false;
  }
  const double t0 = NowSec();
  const unsigned int first = block_begin;
  const unsigned int last = block_end;
  const unsigned int base_off = plan.blocks[first].off;
  unsigned int file_off = 0;
  unsigned int max_block = 0;
  for (unsigned int b = first; b < last; ++b) {
    file_off += plan.blocks[b].size + kTrailerBytes;
    if (plan.blocks[b].size > max_block) max_block = plan.blocks[b].size;
  }
  if (max_block > 48u * 1024u) {
    if (err != nullptr) *err = "block exceeds shared memory";
    return false;
  }

  leveldb::Options options;
  options.block_size = 4096;
  options.block_restart_interval = restart_interval;
  std::vector<unsigned char> index_bytes;
  {
    leveldb::Options index_options = options;
    index_options.block_restart_interval = 1;
    leveldb::BlockBuilder index_block(&index_options);
    for (unsigned int b = first; b < last; ++b) {
      std::string sep = plan.blocks[b].last_key;
      if (b + 1 < last) {
        leveldb::Slice limit(plan.blocks[b + 1].first_key);
        FindShortestSeparatorInternal(&sep, limit);
      } else {
        FindShortSuccessorInternal(&sep);
      }
      std::string handle;
      leveldb::BlockHandle bh;
      bh.set_offset(plan.blocks[b].off - base_off);
      bh.set_size(plan.blocks[b].size);
      bh.EncodeTo(&handle);
      index_block.Add(sep, handle);
    }
    leveldb::Slice raw = index_block.Finish();
    index_bytes.assign(raw.data(), raw.data() + raw.size());
  }
  std::vector<unsigned char> meta_bytes;
  {
    leveldb::BlockBuilder meta(&options);
    leveldb::Slice raw = meta.Finish();
    meta_bytes.assign(raw.data(), raw.data() + raw.size());
  }
  const unsigned int meta_off = file_off;
  const unsigned int meta_size = static_cast<unsigned int>(meta_bytes.size());
  const unsigned int index_off = meta_off + meta_size + kTrailerBytes;
  const unsigned int index_size = static_cast<unsigned int>(index_bytes.size());
  const unsigned int footer_off = index_off + index_size + kTrailerBytes;
  const size_t total_bytes = (size_t)footer_off + 48;
  const double t_plan = NowSec() - t0;
  const double t_index = NowSec() - t0 - t_plan;
  const double t_mark0 = NowSec();

  unsigned char* d_out = static_cast<unsigned char*>(g_scratch.Get(7, file_off, err));
  if (d_out == nullptr) return false;
  if (!EnsureCrcShift(err)) return false;
  if (!CudaOk(cudaMemset(d_out, 0, file_off), "plan out clear", err)) return false;
  EncodePlanKernel<<<last - first, 128, max_block>>>(
      static_cast<const EncodeRecord*>(device_records), d->shared, d->rflag, d->eoff,
      static_cast<const unsigned char*>(device_values), d->boff, d->bsize, d->bfirst,
      d->bcount, d->bnr, first, restart_interval, d_out);
  if (!CudaOk(cudaGetLastError(), "plan encode", err)) return false;
  const double t_enc = NowSec() - t_mark0;
  const double t_alloc = 0;

  const int idx = AcquireSlot();
  unsigned char* host = EnsureSlot(idx, total_bytes, err);
  if (host == nullptr) {
    ReleaseStaged(idx);
    return false;
  }
  if (!CudaOk(cudaMemcpy(host, d_out, file_off, cudaMemcpyDeviceToHost), "plan d2h",
               err)) {
    ReleaseStaged(idx);
    return false;
  }
  const double t_d2h = NowSec() - t_mark0 - t_enc;
  auto append_with_trailer = [](const std::vector<unsigned char>& payload,
                                std::vector<unsigned char>* dst) {
    dst->insert(dst->end(), payload.begin(), payload.end());
    dst->push_back(0);
    unsigned int crc = leveldb::crc32c::Value(
        reinterpret_cast<const char*>(payload.data()), payload.size());
    const char type = 0;
    crc = leveldb::crc32c::Extend(crc, &type, 1);
    const unsigned int masked = leveldb::crc32c::Mask(crc);
    for (int k = 0; k < 4; ++k) {
      dst->push_back(static_cast<unsigned char>((masked >> (8 * k)) & 0xff));
    }
  };
  std::vector<unsigned char> tail;
  append_with_trailer(meta_bytes, &tail);
  append_with_trailer(index_bytes, &tail);
  leveldb::Footer footer;
  leveldb::BlockHandle meta_handle;
  meta_handle.set_offset(meta_off);
  meta_handle.set_size(meta_size);
  leveldb::BlockHandle index_handle;
  index_handle.set_offset(index_off);
  index_handle.set_size(index_size);
  footer.set_metaindex_handle(meta_handle);
  footer.set_index_handle(index_handle);
  std::string footer_bytes;
  footer.EncodeTo(&footer_bytes);
  tail.insert(tail.end(), footer_bytes.begin(), footer_bytes.end());
  std::memcpy(host + file_off, tail.data(), tail.size());

  if (stats != nullptr) {
    const double t_end = NowSec();
    stats->plan_ms = t_plan * 1000.0;
    stats->index_ms = t_index * 1000.0;
    stats->alloc_ms = t_alloc * 1000.0;
    stats->encode_ms = t_enc * 1000.0;
    stats->crc_ms = 0;
    stats->d2h_ms = t_d2h * 1000.0;
    stats->free_ms = 0;
    stats->tail_ms = (t_end - t_mark0 - t_enc - t_d2h) * 1000.0;
    stats->total_ms = (t_end - t0) * 1000.0;
    stats->file_bytes = total_bytes;
    stats->data_blocks = last - first;
  }
  *data = host;
  *bytes = total_bytes;
  *slot = idx;
  return true;
}

void ReleaseStaged(int slot) {
  if (slot < 0 || slot >= kStagedSlots) return;
  {
    std::lock_guard<std::mutex> lock(g_slot_mu);
    g_slots[slot].busy = false;
  }
  g_slot_cv.notify_one();
}

void WarmupSlots(size_t bytes) {
  std::lock_guard<std::mutex> lock(g_encode_mu);
  std::string err;
  for (int i = 0; i < kStagedSlots; ++i) {
    const int idx = AcquireSlot();
    if (EnsureSlot(idx, bytes, &err) == nullptr) {
      ReleaseStaged(idx);
      return;
    }
    ReleaseStaged(idx);
  }
}

bool GpuEncodeTableStaged(const unsigned char* ikeys, unsigned int n,
                          const unsigned int* val_off, const unsigned int* val_len,
                          const void* device_values, int block_size, int restart_interval,
                          unsigned char** data, size_t* bytes, int* slot,
                          EncodeStats* stats, std::string* err,
                          const leveldb::FilterPolicy* filter) {
  std::lock_guard<std::mutex> lock(g_encode_mu);
  const int idx = AcquireSlot();
  EncodeStats local;
  std::string e;
  const bool ok = GpuEncodeTableImpl(ikeys, n, val_off, val_len, nullptr, 0, device_values,
                                     block_size, restart_interval, nullptr, nullptr, idx,
                                     &local, &e, filter);
  if (!ok) {
    ReleaseStaged(idx);
    if (err != nullptr) *err = e;
    return false;
  }
  if (stats != nullptr) *stats = local;
  {
    std::lock_guard<std::mutex> slot_lock(g_slot_mu);
    *data = g_slots[idx].data;
  }
  *bytes = static_cast<size_t>(local.file_bytes);
  *slot = idx;
  return true;
}

bool GpuEncodeTableDevicePtr(const unsigned char* ikeys, unsigned int n,
                             const unsigned int* val_off,
                             const unsigned int* val_len,
                             const void* device_values, int block_size,
                             int restart_interval,
                             std::vector<unsigned char>* file_bytes,
                             EncodeStats* stats, std::string* err,
                             const leveldb::FilterPolicy* filter) {
  std::lock_guard<std::mutex> lock(g_encode_mu);
  return GpuEncodeTableImpl(ikeys, n, val_off, val_len, nullptr, 0, device_values,
                            block_size, restart_interval, file_bytes, nullptr, -1,
                            stats, err, filter);
}

}  // namespace gpuenc
