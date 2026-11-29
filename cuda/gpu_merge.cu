// GPU k-way merge of LevelDB tables: decodes input files on the device, merges
// them by range partitioning, and returns the ordered record stream plus the
// raw input buffer that the records point into.

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <queue>
#include <string>
#include <vector>

#include "cuda/gpu_common.h"
#include "db/dbformat.h"
#include "cuda/gpu_merge.h"
#include "leveldb/env.h"
#include "leveldb/table.h"
#include "table/format.h"
#include "util/coding.h"

namespace {


constexpr int kMaxInternalKey = 24;
constexpr int kMaxRuns = 32;
constexpr int kScanThreads = 1024;  // shared scan width
constexpr int kScanBlock = 1024;    // block width of the keep flag scan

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

// MergedRecord (cuda/gpu_merge.h) is copied from the device with one
// cudaMemcpy per record, so its layout has to alias DRec exactly. It has no
// file_id; the four padding bytes at the end of the structure absorb it.
static_assert(sizeof(gpu_merge::MergedRecord) == sizeof(DRec),
              "MergedRecord must stay the same size as DRec");
static_assert(offsetof(gpu_merge::MergedRecord, k0) == offsetof(DRec, k0),
              "MergedRecord field layout must match DRec");
static_assert(offsetof(gpu_merge::MergedRecord, k1) == offsetof(DRec, k1),
              "MergedRecord field layout must match DRec");
static_assert(offsetof(gpu_merge::MergedRecord, seq) == offsetof(DRec, seq),
              "MergedRecord field layout must match DRec");
static_assert(offsetof(gpu_merge::MergedRecord, type) == offsetof(DRec, type),
              "MergedRecord field layout must match DRec");
static_assert(offsetof(gpu_merge::MergedRecord, val_off) == offsetof(DRec, val_off),
              "MergedRecord field layout must match DRec");
static_assert(offsetof(gpu_merge::MergedRecord, val_len) == offsetof(DRec, val_len),
              "MergedRecord field layout must match DRec");
static_assert(offsetof(gpu_merge::MergedRecord, klen) == offsetof(DRec, klen),
              "MergedRecord field layout must match DRec");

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
                                                   const unsigned char* end,
                                                   unsigned int* out) {
  if (p >= end) return nullptr;
  unsigned int v = *p;
  if ((v & 0x80u) == 0) {
    *out = v;
    return p + 1;
  }
  unsigned int shift = 7;
  unsigned int result = v & 0x7fu;
  ++p;
  while (true) {
    if (p >= end) return nullptr;
    v = *p;
    result |= (v & 0x7fu) << shift;
    ++p;
    if ((v & 0x80u) == 0) break;
    shift += 7;
    if (shift >= 32) return nullptr;  // uint32 values take at most 5 bytes
  }
  *out = result;
  return p;
}

__device__ void DecodeBlock(const unsigned char* __restrict__ raw,
                                  const BlockDesc& bd, unsigned int base,
                                  unsigned int file_id, DRec* __restrict__ out,
                                  unsigned int* __restrict__ count, int* bad) {
  const unsigned char* p = raw + bd.off;
  const unsigned char* end = p + bd.limit;
  unsigned char key[kMaxInternalKey];
  unsigned int klen = 0;
  unsigned int n = 0;
  while (p < end) {
    unsigned int shared, non_shared, vlen;
    p = GetVarint32(p, end, &shared);
    if (p != nullptr) p = GetVarint32(p, end, &non_shared);
    if (p != nullptr) p = GetVarint32(p, end, &vlen);
    if (p == nullptr || shared > kMaxInternalKey ||
        non_shared > kMaxInternalKey - shared ||
        (size_t)(end - p) < (size_t)non_shared + vlen) {
      if (bad != nullptr) *bad = 1;
      p = end;
      break;
    }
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
      for (unsigned int i = 8; i < u && i < kMaxInternalKey; ++i) {
        r.k1 |= (unsigned long long)key[i] << (8 * (i - 8));
      }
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
                            unsigned int* __restrict__ counts, int* __restrict__ bad) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  unsigned int n = 0;
  int local = 0;
  DecodeBlock(raw, bd[b], 0, 0, nullptr, &n, &local);
  if (local != 0) atomicOr(bad, 1);
  counts[b] = n;
}

/**********************************************************************
 * Pass 2: exclusive scan of the block counts on the device. Reads
 * counts[nblocks], writes base[nblocks], the per-run extents and the
 * record total. The block index order is run major, so a segment may
 * span runs; per-run totals are accumulated in shared memory.
 **********************************************************************/
__global__ void ScanCounts(const unsigned int* __restrict__ counts,
                           const unsigned int* __restrict__ bd_file, int nblocks,
                           int runs, unsigned int* __restrict__ base,
                           unsigned int* __restrict__ run_off,
                           unsigned int* __restrict__ run_len,
                           unsigned int* __restrict__ run_end,
                           unsigned int* __restrict__ total_out) {
  __shared__ unsigned int sum[kScanThreads];
  __shared__ unsigned int run_sum[kMaxRuns];
  const int t = threadIdx.x;
  if (t < kMaxRuns) run_sum[t] = 0;
  __syncthreads();

  const int seg = (nblocks + kScanThreads - 1) / kScanThreads;
  const int lo = t * seg;
  const int hi = min(nblocks, lo + seg);
  unsigned int s = 0;
  for (int i = lo; i < hi; ++i) {
    s += counts[i];
    atomicAdd(&run_sum[bd_file[i]], counts[i]);
  }
  sum[t] = s;
  __syncthreads();
  // Hillis-Steele inclusive scan over the segment totals.
  for (int off = 1; off < kScanThreads; off <<= 1) {
    const unsigned int v = (t >= off) ? sum[t - off] : 0u;
    __syncthreads();
    sum[t] += v;
    __syncthreads();
  }
  unsigned int at = (t == 0) ? 0u : sum[t - 1];
  for (int i = lo; i < hi; ++i) {
    base[i] = at;
    at += counts[i];
  }
  if (t == 0) {
    unsigned int off = 0;
    for (int r = 0; r < runs; ++r) {
      run_off[r] = off;
      run_len[r] = run_sum[r];
      off += run_sum[r];
      run_end[r] = off;
    }
    *total_out = off;
  }
}

/**********************************************************************
 * Pass 3: decode every block into the record array.
 **********************************************************************/
__global__ void DecodeAll(const unsigned char* __restrict__ raw,
                          const BlockDesc* __restrict__ bd, int nblocks,
                          const unsigned int* __restrict__ base,
                          const unsigned int* __restrict__ file_id,
                          DRec* __restrict__ out) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  DecodeBlock(raw, bd[b], base[b], file_id[b], out, nullptr, nullptr);
}

/**********************************************************************
 * Pass 4: sample the pivots from the longest run. The run is picked on
 * the device so that the host does not have to inspect the run lengths.
 **********************************************************************/
__global__ void PickPivots(const DRec* __restrict__ rec,
                           const unsigned int* __restrict__ run_off,
                           const unsigned int* __restrict__ run_len, int runs,
                           int npivots, DRec* __restrict__ piv) {
  __shared__ int big;
  if (threadIdx.x == 0) {
    int b = 0;
    for (int r = 1; r < runs; ++r) {
      if (run_len[r] > run_len[b]) b = r;
    }
    big = b;
  }
  __syncthreads();
  const unsigned int start = run_off[big];
  const unsigned int n = run_len[big];
  if (n == 0) return;
  for (int i = threadIdx.x; i < npivots; i += blockDim.x) {
    const unsigned int idx = (unsigned int)((unsigned long long)i * n / npivots);
    piv[i] = rec[start + (idx < n ? idx : n - 1)];
  }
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

/**********************************************************************
 * Pass 5: turn the lower bounds into bucket major slice offsets. One
 * block, one thread per bucket; the bucket offsets need an exclusive
 * scan over the bucket sizes.
 **********************************************************************/
__global__ void Bookkeep(const unsigned int* __restrict__ lbs,
                         const unsigned int* __restrict__ run_off,
                         const unsigned int* __restrict__ run_end, int runs,
                         int npivots, unsigned int* __restrict__ slice_off,
                         unsigned int* __restrict__ slice_end,
                         unsigned int* __restrict__ bucket_off) {
  __shared__ unsigned int scan[kScanThreads];
  const int b = threadIdx.x;
  unsigned int at = 0;
  if (b < npivots) {
    for (int r = 0; r < runs; ++r) {
      const unsigned int lo = (b == 0) ? run_off[r] : lbs[r * npivots + b];
      const unsigned int hi = (b + 1 < npivots) ? lbs[r * npivots + b + 1] : run_end[r];
      slice_off[b * runs + r] = at;
      at += hi - lo;
      slice_end[b * runs + r] = at;
    }
  }
  scan[b] = at;
  __syncthreads();
  for (int off = 1; off < kScanThreads; off <<= 1) {
    const unsigned int v = (b >= off) ? scan[b - off] : 0u;
    __syncthreads();
    scan[b] += v;
    __syncthreads();
  }
  const unsigned int add = (b == 0) ? 0u : scan[b - 1];
  if (b < npivots) {
    for (int r = 0; r < runs; ++r) {
      slice_off[b * runs + r] += add;
      slice_end[b * runs + r] += add;
    }
    bucket_off[b] = add;
  }
  if (b == 0) bucket_off[npivots] = scan[kScanThreads - 1];
}

/**********************************************************************
 * Pass 6: gather every slice into its bucket. One block per slice, so
 * the copy is coalesced; the offsets are bucket major like slice_off.
 **********************************************************************/
__global__ void ScatterSlices(const DRec* __restrict__ rec,
                              const unsigned int* __restrict__ lbs,
                              const unsigned int* __restrict__ run_off,
                              const unsigned int* __restrict__ run_end,
                              const unsigned int* __restrict__ slice_off,
                              const unsigned int* __restrict__ slice_end, int runs,
                              int npivots, DRec* __restrict__ scratch) {
  const int t = blockIdx.x;
  const int b = t / runs;
  const int r = t - b * runs;
  const unsigned int src = (b == 0) ? run_off[r] : lbs[r * npivots + b];
  const unsigned int dst = slice_off[t];
  const int n = (int)(slice_end[t] - dst);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    scratch[dst + i] = rec[src + i];
  }
}

/**********************************************************************
 * Pass 7: for every record in the scratch buffer, find its bucket, then
 * its rank inside that bucket by binary searching all k slices.
 **********************************************************************/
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

/****************************************************
 * Version trimming.
 ****************************************************/

// Returns byte i of the packed user key.
__device__ inline unsigned char DRecKeyByte(const DRec& r, int i) {
  const unsigned long long w = (i < 8) ? r.k0 : r.k1;
  return static_cast<unsigned char>((w >> ((i & 7) * 8)) & 0xFFull);
}

// Reports whether two records carry the same user key.
__device__ inline bool DRecSameUserKey(const DRec& a, const DRec& b) {
  if (a.klen != b.klen) return false;
  for (int i = 0; i < static_cast<int>(a.klen); ++i) {
    if (DRecKeyByte(a, i) != DRecKeyByte(b, i)) return false;
  }
  return true;
}

// Marks the records that survive version trimming. A record is hidden when the
// previous version of the same user key is already visible to the oldest
// snapshot. The first version at or below the snapshot is the one that stays
// visible, so it is kept unless it is a deletion: whether an obsolete deletion
// may be dropped depends on the base level and is resolved on the host.
// Checks that every record points inside the input buffer. A host loop over the
// same records costs about ten milliseconds for a million records, which is why
// the check lives on the device.
__global__ void ValidateRecords(const DRec* __restrict__ recs, unsigned int n,
                                unsigned int raw_total, int* __restrict__ bad) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const DRec& r = recs[i];
  if (r.klen == 0 || r.klen > 16 ||
      static_cast<unsigned long long>(r.val_off) + r.val_len > raw_total) {
    atomicOr(bad, 1);
  }
}

__global__ void MarkKeep(const DRec* __restrict__ recs, unsigned int total,
                         unsigned long long snapshot, int* __restrict__ keep,
                         unsigned int* __restrict__ cand,
                         unsigned int* __restrict__ n_cand) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const DRec& r = recs[i];
  const bool first = (i == 0) || !DRecSameUserKey(recs[i - 1], r);
  const unsigned long long prev = first ? ~0ull : recs[i - 1].seq;
  const int k = (prev > snapshot) ? 1 : 0;
  if (k != 0 && r.type == leveldb::kTypeDeletion &&
      static_cast<unsigned long long>(r.seq) <= snapshot) {
    cand[atomicAdd(n_cand, 1u)] = i;
  }
  keep[i] = k;
}

// Copies the user key and the key length of each candidate into keys[] with a
// 20 byte stride.
__global__ void CollectCandKeys(const DRec* __restrict__ recs,
                                const unsigned int* __restrict__ cand,
                                unsigned int n_cand, unsigned char* __restrict__ keys) {
  const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_cand) return;
  const DRec& r = recs[cand[t]];
  unsigned char* out = keys + 20 * static_cast<size_t>(t);
  for (int i = 0; i < 16; ++i) {
    out[i] = (i < static_cast<int>(r.klen)) ? DRecKeyByte(r, i) : 0;
  }
  const unsigned int len = r.klen;
  for (int i = 0; i < 4; ++i) {
    out[16 + i] = static_cast<unsigned char>((len >> (8 * i)) & 0xff);
  }
}

// Clears the keep flag of the candidates the host decided to drop.
__global__ void ApplyCand(const unsigned int* __restrict__ cand,
                          const unsigned char* __restrict__ drop, unsigned int n_cand,
                          int* __restrict__ keep) {
  const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n_cand && drop[t] != 0) keep[cand[t]] = 0;
}

// Scatters the kept records into dense order. pos holds the inclusive prefix
// sum of the keep flags.
__global__ void ScatterKept(const DRec* __restrict__ recs, const int* __restrict__ pos,
                            const int* __restrict__ keep, unsigned int total,
                            DRec* __restrict__ out) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total || keep[i] == 0) return;
  out[pos[i] - 1] = recs[i];
}


// Inclusive sum of the keep flags inside one block of kScanBlock threads.
__global__ void ScanKeepLocal(const int* __restrict__ keep, unsigned int total,
                              int* __restrict__ pos, int* __restrict__ block_sum) {
  __shared__ int sh[kScanBlock];
  const int t = threadIdx.x;
  const unsigned int i = blockIdx.x * kScanBlock + t;
  const int v = (i < total) ? keep[i] : 0;
  sh[t] = v;
  __syncthreads();
  for (int off = 1; off < kScanBlock; off <<= 1) {
    const int prev = (t >= off) ? sh[t - off] : 0;
    __syncthreads();
    sh[t] += prev;
    __syncthreads();
  }
  if (i < total) pos[i] = sh[t];
  if (t == kScanBlock - 1) block_sum[blockIdx.x] = sh[t];
}

// Exclusive sum over the per block totals.
__global__ void ScanBlockSums(const int* __restrict__ block_sum, int nblocks,
                              int* __restrict__ block_off) {
  __shared__ int sh[kScanBlock];
  int running = 0;
  for (int base = 0; base < nblocks; base += kScanBlock) {
    const int t = threadIdx.x;
    const int idx = base + t;
    const int v = (idx < nblocks) ? block_sum[idx] : 0;
    sh[t] = v;
    __syncthreads();
    for (int off = 1; off < kScanBlock; off <<= 1) {
      const int prev = (t >= off) ? sh[t - off] : 0;
      __syncthreads();
      sh[t] += prev;
      __syncthreads();
    }
    if (idx < nblocks) block_off[idx] = running + sh[t] - v;
    running += sh[kScanBlock - 1];
    __syncthreads();
  }
}

// Turns the per block prefix sums into a global inclusive sum.
__global__ void AddBlockOffsets(int* __restrict__ pos, unsigned int total,
                                const int* __restrict__ block_off) {
  const unsigned int i = blockIdx.x * kScanBlock + threadIdx.x;
  if (i < total) pos[i] += block_off[blockIdx.x];
}

uint64_t NowMicros() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

// Set once a CUDA call fails in a way the caller cannot localize (a sticky
// context fault, an event or allocation error). Once set, every public entry
// point refuses to run and lets the database fall back to the CPU path.
std::atomic<bool> g_failed{false};

// Serializes the whole merge pipeline: the staging, arena and mapping state
// below is process wide, while several databases can merge concurrently.
// std::mutex is not reentrant, so only the public entry points take it and
// the helpers must not.
std::mutex g_merge_mu;

template <typename F>
double TimeMs(F launch) {
  cudaEvent_t a = nullptr, b = nullptr;
  if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) {
    if (a != nullptr) cudaEventDestroy(a);
    g_failed.store(true);
    return 0.0;
  }
  if (cudaEventRecord(a) != cudaSuccess) {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    g_failed.store(true);
    return 0.0;
  }
  launch();
  float ms = 0.0f;
  if (cudaEventRecord(b) != cudaSuccess || cudaEventSynchronize(b) != cudaSuccess ||
      cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    g_failed.store(true);
    return 0.0;
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return static_cast<double>(ms);
}

// Checks the sticky CUDA error of the current thread. Unlike the GPU_CHECK
// helper in gpu_common.h, which is meant for standalone tools, the library
// path only records the fault and lets the caller fall back to the CPU.
bool CheckCuda(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return true;
  g_failed.store(true);
  std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
  return false;
}

struct RunInput {
  std::vector<BlockDesc> blocks;  // offsets already rebased to the shared buffer
};

// Copies one table file into `dst`, which holds at least `fsize` bytes.
bool StageRun(leveldb::Env* env, const std::string& path, uint64_t fsize,
              unsigned char* dst) {
  leveldb::RandomAccessFile* file = nullptr;
  leveldb::Status st = env->NewRandomAccessFile(path, &file);
  if (!st.ok()) {
    std::fprintf(stderr, "%s: %s\n", path.c_str(), st.ToString().c_str());
    return false;
  }
  leveldb::Slice s;
  // Read straight into the staging buffer: one copy instead of two, and no
  // intermediate buffer whose lifetime has to be tracked.
  st = file->Read(0, fsize, &s, reinterpret_cast<char*>(dst));
  if (std::getenv("LEVELDB_GPU_TRACE") != nullptr) {
    std::fprintf(stderr, "[stage] %s fsize=%llu got=%zu dst=%p ok=%d\n", path.c_str(),
                 (unsigned long long)fsize, s.size(), (void*)dst, (int)st.ok());
  }
  const bool ok = st.ok() && s.size() == fsize;
  if (ok && s.data() != reinterpret_cast<const char*>(dst)) {
    memcpy(dst, s.data(), s.size());
  }
  delete file;
  if (!ok) std::fprintf(stderr, "%s: short read\n", path.c_str());
  return ok;
}

// Parses footer and index block of one resident table and appends its data
// block descriptors, with offsets rebased by `base`. Every length and offset
// read from the file is validated first, so a corrupt or truncated table
// fails the merge instead of reading out of bounds.
bool LoadRun(const unsigned char* src, uint64_t fsize, unsigned long long base,
             RunInput* run) {
  if (fsize < leveldb::Footer::kEncodedLength) return false;
  leveldb::Footer footer;
  leveldb::Slice input((const char*)src + fsize - leveldb::Footer::kEncodedLength,
                       leveldb::Footer::kEncodedLength);
  if (!footer.DecodeFrom(&input).ok()) return false;
  const leveldb::BlockHandle ih = footer.index_handle();
  if (ih.offset() + ih.size() > fsize || ih.size() < 8) return false;
  const unsigned char* idx = src + ih.offset();
  const unsigned int isize = (unsigned int)ih.size();
  const unsigned int nrestarts = leveldb::DecodeFixed32((const char*)idx + isize - 4);
  if (isize < 4ull + 4ull * nrestarts) return false;
  const unsigned int limit = isize - 4 - 4 * nrestarts;
  const char* p = (const char*)idx;
  const char* end = p + limit;
  while (p < end) {
    uint32_t shared, non_shared, vlen;
    p = leveldb::GetVarint32Ptr(p, end, &shared);
    p = leveldb::GetVarint32Ptr(p, end, &non_shared);
    p = leveldb::GetVarint32Ptr(p, end, &vlen);
    if (p == nullptr || non_shared > (size_t)(end - p) ||
        vlen > (size_t)(end - p) - non_shared) {
      return false;
    }
    p += non_shared;
    uint64_t off = 0, sz = 0;
    p = leveldb::GetVarint64Ptr(p, p + vlen, &off);
    p = leveldb::GetVarint64Ptr(p, p + vlen, &sz);
    if (p == nullptr || off + sz >= fsize || sz < 8) return false;
    BlockDesc bd;
    bd.off = base + off;
    bd.num_restarts = leveldb::DecodeFixed32((const char*)src + off + sz - 4);
    if (sz < 4ull + 4ull * bd.num_restarts) return false;
    bd.limit = (unsigned int)(sz - 4 - 4 * bd.num_restarts);
    bd.pad = 0;
    if (src[off + sz] != 0) return false;
    run->blocks.push_back(bd);
  }
  return true;
}




}  // namespace

namespace {


// Input files mapped into one contiguous virtual range. Registering the range
// lets the kernels read host page cache directly; cudaHostRegister() rejects
// read-only mappings, hence the writable private mapping below.
struct HostMap {
  void* base = nullptr;
  size_t bytes = 0;
  void* dev = nullptr;
  bool active = false;
};

HostMap g_map;

void UnmapInputs() {
  if (!g_map.active) return;
  cudaHostUnregister(g_map.base);
  munmap(g_map.base, g_map.bytes);
  g_map.base = nullptr;
  g_map.bytes = 0;
  g_map.dev = nullptr;
  g_map.active = false;
}

// Maps the runs back to back and returns a device alias for the range.
bool MapInputs(const std::vector<std::string>& paths, const std::vector<size_t>& sizes,
               std::string* err) {
  UnmapInputs();
  const size_t kPage = 4096;
  size_t total = 0;
  std::vector<size_t> at(sizes.size(), 0);
  for (size_t i = 0; i < sizes.size(); ++i) {
    at[i] = total;
    total += (sizes[i] + kPage - 1) / kPage * kPage;
  }
  void* const base = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (base == MAP_FAILED) {
    *err = "reserve failed";
    return false;
  }
  for (size_t i = 0; i < paths.size(); ++i) {
    const int fd = open(paths[i].c_str(), O_RDONLY);
    if (fd < 0) {
      munmap(base, total);
      *err = "open failed";
      return false;
    }
    void* const want = static_cast<char*>(base) + at[i];
    void* const got =
        mmap(want, sizes[i], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, fd, 0);
    close(fd);
    if (got != want) {
      munmap(base, total);
      *err = "map failed";
      return false;
    }
  }
  if (cudaHostRegister(base, total, cudaHostRegisterMapped) != cudaSuccess) {
    cudaGetLastError();
    munmap(base, total);
    g_failed.store(true);
    *err = "register failed";
    return false;
  }
  void* dev = nullptr;
  if (cudaHostGetDevicePointer(&dev, base, 0) != cudaSuccess) {
    cudaGetLastError();
    cudaHostUnregister(base);
    munmap(base, total);
    g_failed.store(true);
    *err = "alias failed";
    return false;
  }
  g_map.base = base;
  g_map.bytes = total;
  g_map.dev = dev;
  g_map.active = true;
  return true;
}

// Pinned staging buffers for the input files. Two of them let the read of the
// next file overlap the upload of the previous one; with a pageable buffer the
// driver would stage each copy through its own small pinned block and the two
// would serialize.
constexpr int kStages = 2;
unsigned char* g_stage[kStages] = {nullptr, nullptr};
size_t g_stage_cap[kStages] = {0, 0};
cudaEvent_t g_stage_ev[kStages] = {nullptr, nullptr};
cudaStream_t g_stage_stream = nullptr;

unsigned char* StageBuffer(int slot, size_t bytes) {
  if (g_stage_stream == nullptr) {
    if (cudaStreamCreateWithFlags(&g_stage_stream, cudaStreamNonBlocking) != cudaSuccess) {
      cudaGetLastError();
      g_stage_stream = nullptr;
    }
  }
  if (g_stage_cap[slot] >= bytes) return g_stage[slot];
  // The buffer may still be the source of an asynchronous copy issued for the
  // previous file; freeing it first would fault the transfer.
  if (g_stage_ev[slot] != nullptr) {
    if (cudaEventSynchronize(g_stage_ev[slot]) != cudaSuccess) {
      cudaGetLastError();
      g_failed.store(true);
      return nullptr;
    }
  }
  if (g_stage[slot] != nullptr) cudaFreeHost(g_stage[slot]);
  g_stage[slot] = nullptr;
  g_stage_cap[slot] = 0;
  const size_t grow = bytes + bytes / 2 + (1u << 20);
  void* p = nullptr;
  if (cudaHostAlloc(&p, grow, cudaHostAllocDefault) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  g_stage[slot] = static_cast<unsigned char*>(p);
  g_stage_cap[slot] = grow;
  return g_stage[slot];
}

void WarmupStagingImpl(size_t bytes) {
  std::lock_guard<std::mutex> lock(g_merge_mu);
  for (int i = 0; i < kStages; ++i) {
    StageBuffer(i, bytes);
  }
}

// Device memory the merge may claim. Records and scratch buffers each cost 40
// bytes per record, so a large level can exceed the card; the check below turns
// that case into a clean fallback instead of a failed allocation.
std::atomic<size_t> g_budget{6ull << 30};
std::atomic<bool> g_over_budget{false};

// Device buffers reused across merge calls. cudaMalloc and cudaFree are
// synchronous and would otherwise dominate the per-call cost.
constexpr int kArenaSlots = 32;
void* g_arena[kArenaSlots] = {nullptr};
size_t g_arena_cap[kArenaSlots] = {0};

// Returns a device buffer of at least `bytes`, growing it only when needed.
// Returns nullptr on failure; the caller decides whether to fall back.
void* ArenaGet(int slot, size_t bytes) {
  if (g_arena_cap[slot] >= bytes) return g_arena[slot];
  if (g_arena[slot] != nullptr) {
    if (cudaFree(g_arena[slot]) != cudaSuccess) {
      cudaGetLastError();
      g_failed.store(true);
      g_arena[slot] = nullptr;
      g_arena_cap[slot] = 0;
      return nullptr;
    }
    g_arena[slot] = nullptr;
    g_arena_cap[slot] = 0;
  }
  // cudaMalloc plus the first touch of the pages costs milliseconds; keep a
  // margin so a slightly larger job does not reallocate every buffer again.
  const size_t want = bytes + bytes / 2;
  if (cudaMalloc(&g_arena[slot], want) != cudaSuccess) {
    cudaGetLastError();
    g_failed.store(true);
    return nullptr;
  }
  g_arena_cap[slot] = want;
  return g_arena[slot];
}


// Device buffers used by the trimming stage.
constexpr unsigned int kuTrimFailed = 0xFFFFFFFFu;
constexpr int kKeepSlot = 18;
constexpr int kPosSlot = 19;
constexpr int kCandSlot = 20;
constexpr int kCandCountSlot = 21;
constexpr int kCandKeySlot = 22;
constexpr int kCandDropSlot = 23;
constexpr int kBlockSumSlot = 25;
constexpr int kBlockOffSlot = 26;

// Drops the versions hidden by a newer one and the versions below the oldest
// snapshot. Returns the number of surviving records; kuTrimFailed reports an
// error.
unsigned int TrimOnDevice(const DRec* recs, unsigned int total,
                          const gpu_merge::TrimOptions& trim, DRec* out,
                          gpu_merge::Stats* stats, std::string* err) {
  if (total == 0) {
    if (err != nullptr) *err = "trim of an empty record set";
    return kuTrimFailed;
  }
  const int threads = 256;
  const int grid = (static_cast<int>(total) + threads - 1) / threads;
  int* keep = static_cast<int*>(ArenaGet(kKeepSlot, static_cast<size_t>(total) * sizeof(int)));
  int* pos = static_cast<int*>(ArenaGet(kPosSlot, static_cast<size_t>(total) * sizeof(int)));
  unsigned int* cand = static_cast<unsigned int*>(
      ArenaGet(kCandSlot, static_cast<size_t>(total) * sizeof(unsigned int)));
  unsigned int* cand_count =
      static_cast<unsigned int*>(ArenaGet(kCandCountSlot, sizeof(unsigned int)));
  unsigned char* cand_keys =
      static_cast<unsigned char*>(ArenaGet(kCandKeySlot, static_cast<size_t>(total) * 20));
  if (keep == nullptr || pos == nullptr || cand == nullptr ||
      cand_count == nullptr || cand_keys == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return kuTrimFailed;
  }

  const double t0 = NowMicros() / 1000.0;
  if (cudaMemset(cand_count, 0, sizeof(unsigned int)) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "trim memset failed";
    return kuTrimFailed;
  }
  MarkKeep<<<grid, threads>>>(recs, total, trim.smallest_snapshot, keep, cand, cand_count);
  if (!CheckCuda("trim-mark")) {
    if (err != nullptr) *err = "trim-mark kernel failed";
    return kuTrimFailed;
  }

  unsigned int nc = 0;
  if (cudaMemcpy(&nc, cand_count, sizeof(nc), cudaMemcpyDeviceToHost) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "cannot read candidate count";
    return kuTrimFailed;
  }
  if (nc > 0) {
    const int cgrid = (static_cast<int>(nc) + threads - 1) / threads;
    CollectCandKeys<<<cgrid, threads>>>(recs, cand, nc, cand_keys);
    if (!CheckCuda("trim-keys")) {
      if (err != nullptr) *err = "trim-keys kernel failed";
      return kuTrimFailed;
    }
    std::vector<unsigned char> host_keys(static_cast<size_t>(nc) * 20);
    if (cudaMemcpy(host_keys.data(), cand_keys, host_keys.size(),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      g_failed.store(true);
      if (err != nullptr) *err = "cannot read candidate keys";
      return kuTrimFailed;
    }
    std::vector<unsigned char> drop(nc, 0);
    bool any_drop = false;
    for (unsigned int t = 0; t < nc; ++t) {
      const unsigned char* k = host_keys.data() + 20 * static_cast<size_t>(t);
      const unsigned int len = static_cast<unsigned int>(k[16]) |
                               (static_cast<unsigned int>(k[17]) << 8) |
                               (static_cast<unsigned int>(k[18]) << 16) |
                               (static_cast<unsigned int>(k[19]) << 24);
      if (trim.is_base_level != nullptr &&
          trim.is_base_level(trim.ctx, reinterpret_cast<const char*>(k), len)) {
        drop[t] = 1;
        any_drop = true;
      }
    }
    if (any_drop) {
      unsigned char* d_drop = static_cast<unsigned char*>(ArenaGet(kCandDropSlot, nc));
      if (d_drop == nullptr) {
        if (err != nullptr) *err = "device arena allocation failed";
        return kuTrimFailed;
      }
      if (cudaMemcpy(d_drop, drop.data(), nc, cudaMemcpyHostToDevice) != cudaSuccess) {
        g_failed.store(true);
        if (err != nullptr) *err = "cannot upload candidate drops";
        return kuTrimFailed;
      }
      ApplyCand<<<cgrid, threads>>>(cand, d_drop, nc, keep);
      if (!CheckCuda("trim-apply")) {
        if (err != nullptr) *err = "trim-apply kernel failed";
        return kuTrimFailed;
      }
    }
  }

  const int nblocks = (static_cast<int>(total) + kScanBlock - 1) / kScanBlock;
  int* block_sum = static_cast<int*>(ArenaGet(kBlockSumSlot, static_cast<size_t>(nblocks) * sizeof(int)));
  int* block_off = static_cast<int*>(ArenaGet(kBlockOffSlot, static_cast<size_t>(nblocks) * sizeof(int)));
  if (block_sum == nullptr || block_off == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return kuTrimFailed;
  }
  ScanKeepLocal<<<nblocks, kScanBlock>>>(keep, total, pos, block_sum);
  ScanBlockSums<<<1, kScanBlock>>>(block_sum, nblocks, block_off);
  AddBlockOffsets<<<nblocks, kScanBlock>>>(pos, total, block_off);
  if (!CheckCuda("trim-scan")) {
    if (err != nullptr) *err = "trim-scan kernels failed";
    return kuTrimFailed;
  }
  ScatterKept<<<grid, threads>>>(recs, pos, keep, total, out);
  if (!CheckCuda("trim-scatter")) {
    if (err != nullptr) *err = "trim-scatter kernel failed";
    return kuTrimFailed;
  }

  int kept = 0;
  if (cudaMemcpy(&kept, pos + (total - 1), sizeof(kept), cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "cannot read the trimmed record count";
    return kuTrimFailed;
  }
  if (kept < 0 || static_cast<unsigned int>(kept) > total) {
    if (err != nullptr) *err = "trim produced an invalid record count";
    return kuTrimFailed;
  }
  stats->trim_ms = NowMicros() / 1000.0 - t0;
  return static_cast<unsigned int>(kept);
}

// Runs the merge kernels over input bytes already resident on the device. The
// block descriptors carry offsets into `d_raw`; runs are ordered so that block
// index ranges follow the input file order.
bool MergeBlocks(unsigned char* d_raw, size_t raw_total,
                 const std::vector<BlockDesc>& bd,
                 const std::vector<unsigned int>& bd_file, int runs, int pivots,
                 std::vector<gpu_merge::MergedRecord>* records,
                 gpu_merge::DeviceValues* values,
                 gpu_merge::DeviceRecords* device_records,
                 gpu_merge::Stats* stats,
                 std::string* err, const gpu_merge::TrimOptions* trim) {
  const double t_begin = NowMicros() / 1000.0;
  const int nb = static_cast<int>(bd.size());
  const int threads = 128;
  const int grid = (nb + threads - 1) / threads;
  int npivots = pivots;
  if (npivots > kScanThreads) npivots = kScanThreads;

  BlockDesc* d_bd = nullptr;
  unsigned int* d_bdfile = nullptr;
  unsigned int* d_cnt = nullptr;
  unsigned int* d_base = nullptr;
  DRec* d_rec = nullptr;
  d_bd = static_cast<BlockDesc*>(ArenaGet(1, bd.size() * sizeof(BlockDesc)));
  d_bdfile = static_cast<unsigned int*>(ArenaGet(2, bd.size() * sizeof(unsigned int)));
  d_cnt = static_cast<unsigned int*>(ArenaGet(3, bd.size() * sizeof(unsigned int)));
  d_base = static_cast<unsigned int*>(ArenaGet(4, bd.size() * sizeof(unsigned int)));
  if (d_bd == nullptr || d_bdfile == nullptr || d_cnt == nullptr || d_base == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return false;
  }

  if (cudaMemcpy(d_bd, bd.data(), bd.size() * sizeof(BlockDesc),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_bdfile, bd_file.data(), bd_file.size() * sizeof(unsigned int),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "block descriptor upload failed";
    return false;
  }

  unsigned int* d_run_off = nullptr;
  unsigned int* d_run_len = nullptr;
  unsigned int* d_run_end = nullptr;
  unsigned int* d_total = nullptr;
  DRec* d_piv = nullptr;
  unsigned int* d_lbs = nullptr;
  unsigned int* d_slice_off = nullptr;
  unsigned int* d_slice_end = nullptr;
  unsigned int* d_bucket_off = nullptr;
  unsigned int* d_dbg = nullptr;
  d_run_off = static_cast<unsigned int*>(ArenaGet(7, kMaxRuns * sizeof(unsigned int)));
  d_run_len = static_cast<unsigned int*>(ArenaGet(8, kMaxRuns * sizeof(unsigned int)));
  d_run_end = static_cast<unsigned int*>(ArenaGet(15, kMaxRuns * sizeof(unsigned int)));
  d_total = static_cast<unsigned int*>(ArenaGet(17, sizeof(unsigned int)));
  d_piv = static_cast<DRec*>(ArenaGet(6, static_cast<size_t>(npivots) * sizeof(DRec)));
  d_lbs = static_cast<unsigned int*>(
      ArenaGet(9, static_cast<size_t>(runs) * npivots * sizeof(unsigned int)));
  d_slice_off = static_cast<unsigned int*>(
      ArenaGet(12, static_cast<size_t>(runs) * npivots * sizeof(unsigned int)));
  d_slice_end = static_cast<unsigned int*>(
      ArenaGet(13, static_cast<size_t>(runs) * npivots * sizeof(unsigned int)));
  d_bucket_off = static_cast<unsigned int*>(ArenaGet(14, (npivots + 1) * sizeof(unsigned int)));
  d_dbg = static_cast<unsigned int*>(ArenaGet(16, sizeof(unsigned int)));
  if (d_run_off == nullptr || d_run_len == nullptr || d_run_end == nullptr ||
      d_total == nullptr || d_piv == nullptr || d_lbs == nullptr ||
      d_slice_off == nullptr || d_slice_end == nullptr || d_bucket_off == nullptr ||
      d_dbg == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return false;
  }
  if (cudaMemset(d_dbg, 0, sizeof(unsigned int)) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "debug buffer memset failed";
    return false;
  }
  // Slot 31 is reserved for the error flag: slot 18 belongs to the trim stage.
  int* d_bad = static_cast<int*>(ArenaGet(31, sizeof(int)));
  if (d_bad == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return false;
  }
  if (cudaMemset(d_bad, 0, sizeof(int)) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "error flag memset failed";
    return false;
  }

  // CountBlocks and ScanCounts replace the former host side prefix sum, so no
  // block count leaves the device.
  stats->count_ms = TimeMs([&] {
    CountBlocks<<<grid, threads>>>(d_raw, d_bd, nb, d_cnt, d_bad);
    ScanCounts<<<1, kScanThreads>>>(d_cnt, d_bdfile, nb, runs, d_base, d_run_off,
                                    d_run_len, d_run_end, d_total);
  });
  if (!CheckCuda("count")) {
    if (err != nullptr) *err = "merge kernel failed: count";
    return false;
  }

  int bad = 0;
  if (cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "cannot read the block error flag";
    return false;
  }
  if (bad != 0) {
    if (err != nullptr) *err = "input block has an unexpected layout";
    return false;
  }
  unsigned int total = 0;
  if (cudaMemcpy(&total, d_total, sizeof(total), cudaMemcpyDeviceToHost) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "cannot read the record count";
    return false;
  }
  if (total == 0) {
    if (err != nullptr) *err = "no records in the input files";
    return false;
  }

  // Three record arrays plus the raw input must fit: anything larger is left to
  // the CPU path, which has the whole address space to work with.
  const size_t need = static_cast<size_t>(raw_total) +
                      static_cast<size_t>(total) * sizeof(DRec) * 3;
  const size_t budget = g_budget.load(std::memory_order_relaxed);
  if (budget != 0 && need > budget) {
    g_over_budget.store(true, std::memory_order_relaxed);
    if (err != nullptr) {
      *err = "inputs need " + std::to_string(need >> 20) + " MiB of device memory, budget is " +
             std::to_string(budget >> 20) + " MiB";
    }
    return false;
  }

  d_rec = static_cast<DRec*>(ArenaGet(5, static_cast<size_t>(total) * sizeof(DRec)));
  if (d_rec == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return false;
  }
  stats->decode_ms = TimeMs([&] {
    DecodeAll<<<grid, threads>>>(d_raw, d_bd, nb, d_base, d_bdfile, d_rec);
  });
  if (!CheckCuda("decode")) {
    if (err != nullptr) *err = "merge kernel failed: decode";
    return false;
  }

  // Pivots, lower bounds and bucket bookkeeping stay on the device: PickPivots
  // selects the longest run, Bookkeep builds the bucket major slice table.
  stats->pivot_ms = TimeMs([&] {
    PickPivots<<<1, 256>>>(d_rec, d_run_off, d_run_len, runs, npivots, d_piv);
    LowerBounds<<<(runs * npivots + threads - 1) / threads, threads>>>(
        d_rec, d_run_off, d_run_len, runs, d_piv, npivots, d_lbs);
    Bookkeep<<<1, kScanThreads>>>(d_lbs, d_run_off, d_run_end, runs, npivots,
                                  d_slice_off, d_slice_end, d_bucket_off);
  });
  if (!CheckCuda("pivots")) {
    if (err != nullptr) *err = "merge kernel failed: pivots";
    return false;
  }

  DRec* d_scratch = nullptr;
  DRec* d_out = nullptr;
  d_scratch = static_cast<DRec*>(ArenaGet(10, static_cast<size_t>(total) * sizeof(DRec)));
  d_out = static_cast<DRec*>(ArenaGet(11, static_cast<size_t>(total) * sizeof(DRec)));
  if (d_scratch == nullptr || d_out == nullptr) {
    if (err != nullptr) *err = "device arena allocation failed";
    return false;
  }

  // One block per slice keeps the gather fully coalesced; the previous version
  // had one thread per slice and reached only 88 GB/s.
  stats->place_ms = TimeMs([&] {
    ScatterSlices<<<runs * npivots, 256>>>(d_rec, d_lbs, d_run_off, d_run_end, d_slice_off,
                                           d_slice_end, runs, npivots, d_scratch);
  });
  if (!CheckCuda("place")) {
    if (err != nullptr) *err = "merge kernel failed: place";
    return false;
  }
  stats->rank_ms = TimeMs([&] {
    BucketRank<<<(total + 255) / 256, 256>>>(d_scratch, d_piv, npivots, d_bucket_off,
                                             d_slice_off, d_slice_end, runs, total, d_out,
                                             d_dbg);
  });
  if (!CheckCuda("rank")) {
    if (err != nullptr) *err = "merge kernel failed: rank";
    return false;
  }

  // Hidden versions are dropped before the records leave the device, so the
  // host never sees the shadowed copies.
  const DRec* d_result = d_out;
  unsigned int result_total = total;
  if (trim != nullptr && trim->enabled) {
    result_total = TrimOnDevice(d_out, total, *trim, d_scratch, stats, err);
    if (result_total == kuTrimFailed) return false;
    d_result = d_scratch;
  }

  // Validate on the device: a host loop over the same records costs about ten
  // milliseconds per million records.
  if (cudaMemset(d_bad, 0, sizeof(int)) != cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "error flag memset failed";
    return false;
  }
  if (result_total > 0) {
    ValidateRecords<<<(result_total + 255) / 256, 256>>>(d_result, result_total,
                                                         static_cast<unsigned int>(raw_total),
                                                         d_bad);
    if (cudaGetLastError() != cudaSuccess) {
      g_failed.store(true);
      if (err != nullptr) *err = "merge kernel failed: validate";
      return false;
    }
  }
  int bad_record = 0;
  if (cudaMemcpy(&bad_record, d_bad, sizeof(bad_record), cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    g_failed.store(true);
    if (err != nullptr) *err = "cannot read the validation flag";
    return false;
  }
  if (bad_record != 0) {
    if (err != nullptr) *err = "merged record out of range";
    return false;
  }

  // DRec and MergedRecord share the same field order, and MergedRecord is the
  // 40-byte prefix of DRec, so the transfer needs no per-record conversion.
  if (device_records != nullptr) {
    device_records->data = d_result;
    device_records->count = result_total;
  }
  stats->d2h_records_ms = 0.0;
  if (records != nullptr) {
    records->resize(result_total);
    const double t_d2h = NowMicros() / 1000.0;
    if (result_total > 0) {
      if (cudaMemcpy(&(*records)[0], d_result,
                     static_cast<size_t>(result_total) * sizeof(DRec),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        g_failed.store(true);
        if (err != nullptr) *err = "cannot copy merge results";
        return false;
      }
    }
    stats->d2h_records_ms = NowMicros() / 1000.0 - t_d2h;
  }
  stats->gather_ms = (NowMicros() / 1000.0) - t_begin;
  stats->records = total;
  stats->kept = result_total;

  values->data = d_raw;
  values->bytes = raw_total;
  values->host_mapped = false;
  stats->values_ms = (NowMicros() / 1000.0) - t_begin;
  // Whatever the stage timers did not account for: device buffer allocation,
  // stream setup and the implicit synchronisation of the first use.
  stats->other_ms = (NowMicros() / 1000.0) - t_begin -
                    (stats->load_ms + stats->h2d_ms + stats->count_ms +
                     stats->decode_ms + stats->pivot_ms + stats->place_ms +
                     stats->rank_ms + stats->trim_ms + stats->d2h_records_ms +
                     stats->fix_ms);
  return true;
}

}  // namespace

namespace gpu_merge {

void WarmupStaging(size_t bytes) { WarmupStagingImpl(bytes); }

bool GpuFailed() { return g_failed.load(); }

void SetMemoryBudget(size_t bytes) { g_budget.store(bytes, std::memory_order_relaxed); }

bool OverBudget() { return g_over_budget.load(std::memory_order_relaxed); }

namespace {

// Reads exactly `len` bytes at `off` through the file's random access interface.
bool ReadExact(leveldb::RandomAccessFile* file, uint64_t off, size_t len,
               std::string* out) {
  out->resize(len);
  leveldb::Slice s;
  leveldb::Status st = file->Read(off, len, &s, &(*out)[0]);
  if (!st.ok() || s.size() != len) return false;
  if (s.data() != out->data()) std::memcpy(&(*out)[0], s.data(), len);
  return true;
}

struct IndexEntry {
  std::string sep;
  uint64_t off;
  uint64_t size;
};

// Reads the footer and the index block, leaving the data blocks on disk.
bool LoadIndexEntries(leveldb::RandomAccessFile* file, uint64_t fsize,
                      std::vector<IndexEntry>* out) {
  if (fsize < leveldb::Footer::kEncodedLength) return false;
  std::string fb;
  if (!ReadExact(file, fsize - leveldb::Footer::kEncodedLength,
                 leveldb::Footer::kEncodedLength, &fb)) {
    return false;
  }
  leveldb::Footer footer;
  leveldb::Slice fs(fb);
  if (!footer.DecodeFrom(&fs).ok()) return false;
  const leveldb::BlockHandle ih = footer.index_handle();
  std::string ib;
  if (!ReadExact(file, ih.offset(), static_cast<size_t>(ih.size()), &ib)) {
    return false;
  }
  if (ib.size() < 4) return false;
  const uint32_t nr = leveldb::DecodeFixed32(ib.data() + ib.size() - 4);
  if (ib.size() < 4ull + 4ull * nr) return false;
  const size_t limit = ib.size() - 4 - 4ull * nr;
  leveldb::Slice p(ib.data(), limit);
  std::string key;
  while (!p.empty()) {
    uint32_t shared = 0, non_shared = 0, vlen = 0;
    if (!leveldb::GetVarint32(&p, &shared) || !leveldb::GetVarint32(&p, &non_shared) ||
        !leveldb::GetVarint32(&p, &vlen) || shared > key.size() ||
        p.size() < static_cast<size_t>(non_shared) + vlen) {
      return false;
    }
    key.resize(shared);
    key.append(p.data(), non_shared);
    p.remove_prefix(non_shared);
    leveldb::Slice v = p;
    p.remove_prefix(vlen);
    leveldb::BlockHandle bh;
    if (!bh.DecodeFrom(&v).ok()) return false;
    out->push_back(IndexEntry{key, bh.offset(), bh.size()});
  }
  return true;
}

bool UserKeyInRange(const leveldb::Slice& uk, const std::string& begin,
                    const std::string& end) {
  const leveldb::Comparator* cmp = leveldb::BytewiseComparator();
  if (!begin.empty() && cmp->Compare(uk, begin) < 0) return false;
  if (!end.empty() && cmp->Compare(uk, end) >= 0) return false;
  return true;
}

}  // namespace

size_t MemoryBudget() { return g_budget.load(std::memory_order_relaxed); }

size_t DeviceFreeMemory() {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return free_bytes;
}

bool PlanRanges(const std::vector<std::string>& paths,
                std::vector<std::string>* boundaries, std::string* err,
                size_t target_bytes) {
  boundaries->clear();
  const size_t budget = g_budget.load(std::memory_order_relaxed);
  if (budget == 0 && target_bytes == 0) return true;
  const int runs = static_cast<int>(paths.size());
  if (runs < 1) return true;
  leveldb::Env* env = leveldb::Env::Default();
  const leveldb::Comparator* cmp = leveldb::BytewiseComparator();
  const size_t target = target_bytes != 0 ? target_bytes : budget - budget / 10;
  leveldb::Options opt;
  opt.env = env;
  std::vector<leveldb::RandomAccessFile*> files(runs, nullptr);
  std::vector<leveldb::Table*> tables(runs, nullptr);
  std::vector<leveldb::Iterator*> its(runs, nullptr);
  auto close_all = [&]() {
    for (int r = 0; r < runs; ++r) {
      delete its[r];
      delete tables[r];
      delete files[r];
    }
  };
  auto fail = [&](const std::string& what) {
    close_all();
    if (err != nullptr) *err = what;
    return false;
  };
  for (int r = 0; r < runs; ++r) {
    uint64_t fsize = 0;
    if (!env->NewRandomAccessFile(paths[r], &files[r]).ok()) {
      return fail("cannot open " + paths[r]);
    }
    if (!env->GetFileSize(paths[r], &fsize).ok()) {
      return fail("cannot stat " + paths[r]);
    }
    if (!leveldb::Table::Open(opt, files[r], fsize, &tables[r]).ok()) {
      return fail("cannot open table " + paths[r]);
    }
    leveldb::ReadOptions ro;
    ro.verify_checksums = true;
    its[r] = tables[r]->NewIterator(ro);
    its[r]->SeekToFirst();
  }
  struct Head {
    std::string key;
    int run;
  };
  struct HeadCmp {
    const leveldb::InternalKeyComparator* icmp;
    bool operator()(const Head& a, const Head& b) const {
      const int c = icmp->Compare(a.key, b.key);
      if (c != 0) return c > 0;
      return a.run > b.run;
    }
  };
  leveldb::InternalKeyComparator icmp(cmp);
  std::priority_queue<Head, std::vector<Head>, HeadCmp> pq(HeadCmp{&icmp});
  for (int r = 0; r < runs; ++r) {
    if (its[r]->Valid()) pq.push(Head{its[r]->key().ToString(), r});
  }
  std::string current;
  bool started = false;
  size_t n = 0;
  size_t raw = 0;
  while (!pq.empty()) {
    const Head h = pq.top();
    pq.pop();
    leveldb::Iterator* it = its[h.run];
    const leveldb::Slice uk = leveldb::ExtractUserKey(h.key);
    if (!started) {
      current.assign(uk.data(), uk.size());
      started = true;
    } else if (cmp->Compare(uk, current) != 0) {
      const size_t need = raw + n * sizeof(DRec) * 3;
      if (n > 0 && need > target) {
        boundaries->push_back(uk.ToString());
        n = 0;
        raw = 0;
      }
      current.assign(uk.data(), uk.size());
    }
    raw += h.key.size() + it->value().size() + 32;
    ++n;
    it->Next();
    if (it->Valid()) pq.push(Head{it->key().ToString(), h.run});
  }
  close_all();
  return true;
}

bool MergeRange(const std::vector<std::string>& paths, const std::string& begin,
                const std::string& end, int pivots,
                std::vector<MergedRecord>* records, DeviceValues* values,
                Stats* stats, std::string* err, const TrimOptions* trim) {
  records->clear();
  values->data = nullptr;
  values->bytes = 0;
  values->host_mapped = false;
  if (g_failed.load()) {
    if (err != nullptr) *err = "cuda context unusable after an earlier fault";
    return false;
  }
  std::lock_guard<std::mutex> lock(g_merge_mu);
  const int runs = static_cast<int>(paths.size());
  if (runs < 1 || runs > kMaxRuns) {
    if (err != nullptr) *err = "run count out of range";
    return false;
  }
  if (pivots < 1) pivots = 1;
  g_over_budget.store(false, std::memory_order_relaxed);
  leveldb::Env* env = leveldb::Env::Default();
  const leveldb::Comparator* cmp = leveldb::BytewiseComparator();
  const size_t kPage = 4096;
  const double t_begin = NowMicros() / 1000.0;
  std::vector<leveldb::RandomAccessFile*> files(runs, nullptr);
  std::vector<std::vector<IndexEntry>> indexes(runs);
  std::vector<size_t> span_begin(runs, 0);
  std::vector<size_t> span_len(runs, 0);
  std::vector<size_t> run_at(runs, 0);
  std::vector<int> first(runs, -1);
  std::vector<int> last(runs, -1);
  std::vector<std::vector<unsigned char>> spans(runs);
  auto close_files = [&]() {
    for (int r = 0; r < runs; ++r) delete files[r];
  };
  auto fail = [&](const std::string& what) {
    close_files();
    if (err != nullptr) *err = what;
    return false;
  };
  size_t raw_total = 0;
  for (int r = 0; r < runs; ++r) {
    uint64_t fsize = 0;
    if (!env->NewRandomAccessFile(paths[r], &files[r]).ok()) {
      return fail("cannot open " + paths[r]);
    }
    if (!env->GetFileSize(paths[r], &fsize).ok()) {
      return fail("cannot stat " + paths[r]);
    }
    if (!LoadIndexEntries(files[r], fsize, &indexes[r])) {
      return fail("cannot read index of " + paths[r]);
    }
    if (indexes[r].empty()) return fail("empty index in " + paths[r]);
    for (int i = 0; i < static_cast<int>(indexes[r].size()); ++i) {
      bool keep = true;
      if (!begin.empty() &&
          cmp->Compare(leveldb::ExtractUserKey(indexes[r][i].sep), begin) < 0) {
        keep = false;
      }
      if (keep && !end.empty() && i > 0 &&
          cmp->Compare(leveldb::ExtractUserKey(indexes[r][i - 1].sep), end) >= 0) {
        keep = false;
      }
      if (keep) {
        if (first[r] < 0) first[r] = i;
        last[r] = i;
      }
    }
    if (first[r] < 0) continue;
    const uint64_t sb = indexes[r][first[r]].off;
    const IndexEntry& le = indexes[r][last[r]];
    const uint64_t se = le.off + le.size + 5;
    span_begin[r] = static_cast<size_t>(sb);
    span_len[r] = static_cast<size_t>(se - sb);
    spans[r].resize(span_len[r]);
    leveldb::Slice s;
    leveldb::Status st = files[r]->Read(sb, span_len[r], &s,
                                        reinterpret_cast<char*>(spans[r].data()));
    if (!st.ok() || s.size() != span_len[r]) return fail("cannot read " + paths[r]);
    if (s.data() != reinterpret_cast<char*>(spans[r].data())) {
      std::memcpy(spans[r].data(), s.data(), span_len[r]);
    }
    run_at[r] = raw_total;
    raw_total += (span_len[r] + kPage - 1) / kPage * kPage;
  }
  if (raw_total == 0) {
    close_files();
    return true;
  }
  const size_t budget = g_budget.load(std::memory_order_relaxed);
  if (budget != 0 && raw_total > budget) {
    g_over_budget.store(true, std::memory_order_relaxed);
    if (err != nullptr) {
      *err = "range occupies " + std::to_string(raw_total >> 20) +
             " MiB, budget is " + std::to_string(budget >> 20) + " MiB";
    }
    close_files();
    return false;
  }
  unsigned char* d_raw = static_cast<unsigned char*>(ArenaGet(0, raw_total));
  if (d_raw == nullptr) {
    close_files();
    if (err != nullptr) *err = "cannot allocate device input buffer";
    return false;
  }
  std::vector<BlockDesc> bd;
  std::vector<unsigned int> bd_file;
  for (int r = 0; r < runs; ++r) {
    if (span_len[r] == 0) continue;
    if (cudaMemcpy(d_raw + run_at[r], spans[r].data(), span_len[r],
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      close_files();
      g_failed.store(true);
      if (err != nullptr) *err = "range staging copy failed";
      return false;
    }
    for (int i = first[r]; i <= last[r]; ++i) {
      const IndexEntry& e = indexes[r][i];
      const size_t local = static_cast<size_t>(e.off - span_begin[r]);
      const uint32_t nr = leveldb::DecodeFixed32(
          reinterpret_cast<const char*>(spans[r].data()) + local + e.size - 4);
      if (spans[r][local + e.size] != 0) {
        close_files();
        if (err != nullptr) *err = "compressed block in " + paths[r];
        return false;
      }
      BlockDesc b;
      b.off = run_at[r] + local;
      b.num_restarts = nr;
      b.limit = static_cast<unsigned int>(e.size - 4 - 4ull * nr);
      b.pad = 0;
      bd.push_back(b);
      bd_file.push_back(static_cast<unsigned int>(r));
    }
  }
  close_files();
  const double t_upload = NowMicros() / 1000.0;
  stats->load_ms = t_upload - t_begin;
  stats->h2d_ms = 0.0;
  if (!MergeBlocks(d_raw, raw_total, bd, bd_file, runs, pivots, records, values,
                   nullptr, stats, err, trim)) {
    return false;
  }
  size_t w = 0;
  for (size_t i = 0; i < records->size(); ++i) {
    const MergedRecord& rec = (*records)[i];
    const leveldb::Slice uk(reinterpret_cast<const char*>(&rec.k0), rec.klen);
    if (!UserKeyInRange(uk, begin, end)) continue;
    (*records)[w++] = rec;
  }
  records->resize(w);
  stats->kept = w;
  return true;
}

bool Merge(const std::vector<std::string>& paths, int pivots,
           std::vector<MergedRecord>* records, DeviceValues* values, Stats* stats,
           std::string* err, const TrimOptions* trim,
           DeviceRecords* device_records) {
  if (g_failed.load()) {
    if (err != nullptr) *err = "cuda context unusable after an earlier fault";
    return false;
  }
  std::lock_guard<std::mutex> lock(g_merge_mu);
  leveldb::Env* env = leveldb::Env::Default();
  const int runs = static_cast<int>(paths.size());
  if (runs < 1 || runs > kMaxRuns) {
    *err = "run count out of range";
    return false;
  }
  if (pivots < 1) pivots = 1;
  g_over_budget.store(false, std::memory_order_relaxed);

  const size_t kPage = 4096;
  std::vector<size_t> run_bytes(runs, 0);
  std::vector<size_t> run_at(runs, 0);
  size_t raw_total = 0;
  for (int r = 0; r < runs; ++r) {
    uint64_t fsize = 0;
    if (!env->GetFileSize(paths[r], &fsize).ok()) {
      *err = "cannot stat " + paths[r];
      return false;
    }
    run_bytes[r] = static_cast<size_t>(fsize);
    // Each run starts on a page boundary so that it can be mapped in place.
    run_at[r] = raw_total;
    raw_total += (run_bytes[r] + kPage - 1) / kPage * kPage;
  }
  // The input files are read through a registered mapping when the driver
  // accepts it, which avoids the pageable staging copy and lets the parser
  // work directly on the mapped bytes. Each run is still copied into the
  // device buffer afterwards: the mapping reserves PROT_NONE gaps between
  // page-aligned runs, and those gaps must never be copied. Pageable staging
  // is the default: pinned staging on this driver produced MMU faults and
  // checksum mismatches under pressure.
  std::string map_err;
  const bool mapped = std::getenv("LEVELDB_GPU_MAP") != nullptr &&
                      MapInputs(paths, run_bytes, &map_err);
  // At least the raw input has to fit before any device buffer is claimed. The
  // exact figure, which also covers the three record arrays, is checked once the
  // record count is known; inputs above the budget are reported as over budget
  // so that the caller can plan key ranges instead of falling back outright.
  const size_t budget = g_budget.load(std::memory_order_relaxed);
  if (budget != 0 && raw_total > budget) {
    g_over_budget.store(true, std::memory_order_relaxed);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "inputs occupy %zu MiB, budget is %zu MiB",
                  raw_total >> 20, budget >> 20);
    if (err != nullptr) *err = buf;
    return false;
  }
  unsigned char* d_raw = static_cast<unsigned char*>(ArenaGet(0, raw_total));
  if (d_raw == nullptr) {
    *err = "cannot allocate device input buffer";
    return false;
  }
  const double t_start = NowMicros() / 1000.0;
  const double t_stage_begin = t_start;
  std::vector<RunInput> inputs(runs);
  std::vector<BlockDesc> bd;
  std::vector<unsigned int> bd_file;
  std::vector<unsigned char> pageable;
  {
    for (int r = 0; r < runs; ++r) {
      unsigned char* dst = nullptr;
      if (!mapped) {
        pageable.resize(run_bytes[r]);
        dst = pageable.data();
        if (!StageRun(env, paths[r], run_bytes[r], dst)) {
          *err = "cannot stage " + paths[r];
          return false;
        }
      }
      const unsigned char* const src =
          mapped ? static_cast<const unsigned char*>(g_map.base) + run_at[r] : dst;
      if (!LoadRun(src, run_bytes[r], run_at[r], &inputs[r])) {
        if (mapped) UnmapInputs();
        *err = "cannot parse " + paths[r];
        return false;
      }
      for (const BlockDesc& b : inputs[r].blocks) {
        bd.push_back(b);
        bd_file.push_back(static_cast<unsigned int>(r));
      }
      const cudaError_t e = cudaMemcpy(
          d_raw + run_at[r],
          mapped ? static_cast<const unsigned char*>(g_map.base) + run_at[r] : dst,
          run_bytes[r], cudaMemcpyHostToDevice);
      if (e != cudaSuccess) {
        if (mapped) UnmapInputs();
        g_failed.store(true);
        if (err != nullptr) {
          *err = std::string(cudaGetErrorString(e)) + " (copy of " +
                 std::to_string(run_bytes[r]) + " bytes for " + paths[r] + ")";
        }
        return false;
      }
    }
  }
  stats->load_ms = NowMicros() / 1000.0 - t_stage_begin;
  stats->h2d_ms = 0.0;
  stats->assemble_ms = 0;

  if (!MergeBlocks(d_raw, raw_total, bd, bd_file, runs, pivots, records,
                   values, device_records, stats, err, trim)) {
    if (mapped) UnmapInputs();
    return false;
  }
  if (mapped) UnmapInputs();
  return true;
}

// Merges without copying the record array to host memory. The returned pointer
// is valid until the next merge call.
bool MergeDevice(const std::vector<std::string>& paths, int pivots,
                 DeviceRecords* device_records, DeviceValues* values, Stats* stats,
                 std::string* err, const TrimOptions* trim) {
  return Merge(paths, pivots, nullptr, values, stats, err, trim, device_records);
}

// Copies the device value buffer back to host memory.
bool Merge(const std::vector<std::string>& paths, int pivots,
           std::vector<MergedRecord>* records, std::string* raw, Stats* stats,
           std::string* err, const TrimOptions* trim) {
  DeviceValues values;
  if (!Merge(paths, pivots, records, &values, stats, err, trim)) return false;
  raw->resize(values.bytes);
  bool ok = true;
  if (values.bytes > 0) {
    if (cudaMemcpy(&(*raw)[0], values.data, values.bytes, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      g_failed.store(true);
      if (err != nullptr) *err = "cannot copy the merged values";
      ok = false;
    }
  }
  ReleaseValues(&values);
  return ok;
}

void ReleaseValues(DeviceValues* values) {
  if (values == nullptr) return;
  std::lock_guard<std::mutex> lock(g_merge_mu);
  if (values->host_mapped) UnmapInputs();
  values->data = nullptr;
  values->bytes = 0;
  values->host_mapped = false;
}

}  // namespace gpu_merge
