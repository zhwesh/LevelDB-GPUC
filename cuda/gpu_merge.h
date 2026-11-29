// GPU k-way merge over LevelDB tables.
#ifndef LEVELDB_CUDA_GPU_MERGE_H_
#define LEVELDB_CUDA_GPU_MERGE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace gpu_merge {

// One merged record. The user key occupies at most 16 bytes and is stored
// little-endian in k0 (bytes 0..7) and k1 (bytes 8..15). val_off indexes into
// the raw buffer returned by Merge().
struct MergedRecord {
  unsigned long long k0;
  unsigned long long k1;
  unsigned int seq;
  unsigned int type;
  unsigned int val_off;
  unsigned int val_len;
  unsigned int klen;
};

// Resolves whether a deletion may be dropped at the output level. Called once
// per candidate user key, in ascending key order, which matches
// Compaction::IsBaseLevelForKey().
using BaseLevelFn = bool (*)(void* ctx, const char* user_key, size_t len);

// Version trimming performed on the device. Records hidden by a newer version,
// and versions below the oldest snapshot, never leave the GPU.
struct TrimOptions {
  bool enabled = false;
  unsigned long long smallest_snapshot = 0;
  BaseLevelFn is_base_level = nullptr;
  void* ctx = nullptr;
};

// Merged records that stay on the device. The pointer is valid until the next
// merge call; the caller encodes them before releasing the arena.
struct DeviceRecords {
  const void* data = nullptr;
  unsigned int count = 0;
};

// Device buffer holding the concatenated input bytes that val_off indexes
// into. Owned by the merge module and reused by later calls.
struct DeviceValues {
  const void* data = nullptr;
  size_t bytes = 0;
  // True when the bytes stay in host page cache and the kernels read them
  // through the mapping; the caller must release the mapping when done.
  bool host_mapped = false;
};

struct Stats {
  double load_ms = 0;
  double assemble_ms = 0;
  double d2h_records_ms = 0;
  double fix_ms = 0;
  double h2d_ms = 0;
  double count_ms = 0;
  double decode_ms = 0;
  double pivot_ms = 0;
  double place_ms = 0;
  double rank_ms = 0;
  double gather_ms = 0;
  double values_ms = 0;
  double other_ms = 0;
  double trim_ms = 0;
  unsigned long long records = 0;
  unsigned long long kept = 0;
};

// Merges the given table files in InternalKey order. The records are returned
// in host memory; the bytes their values point into stay on the device.
bool Merge(const std::vector<std::string>& paths, int pivots,
           std::vector<MergedRecord>* records, DeviceValues* values, Stats* stats,
           std::string* err, const TrimOptions* trim = nullptr,
           DeviceRecords* device_records = nullptr);

// Merges without copying the records to host memory.
bool MergeDevice(const std::vector<std::string>& paths, int pivots,
                 DeviceRecords* device_records, DeviceValues* values, Stats* stats,
                 std::string* err, const TrimOptions* trim = nullptr);

// Splits the input keys into ranges whose estimated device footprint stays
// under the current budget. A boundary is a user key that starts the next range,
// so every version of a user key stays in one range. The estimate is derived
// from the input records themselves; a range can still be rejected when the
// block overhead is larger than expected.
bool PlanRanges(const std::vector<std::string>& paths,
                std::vector<std::string>* boundaries, std::string* err,
                size_t target_bytes = 0);

// Merges the records with user keys in [begin, end). An empty bound leaves that
// side unbounded. Callers only use 16-byte user keys, so an empty bound cannot
// collide with a real key.
bool MergeRange(const std::vector<std::string>& paths, const std::string& begin,
                const std::string& end, int pivots,
                std::vector<MergedRecord>* records, DeviceValues* values,
                Stats* stats, std::string* err,
                const TrimOptions* trim = nullptr);

// Current device memory budget in bytes. Zero means no limit.
size_t MemoryBudget();

// Free device memory in bytes, or zero when no usable device is present.
size_t DeviceFreeMemory();

// Releases the input mapping held by `values`. Safe to call on values whose
// bytes live in device memory or that were already released.
void ReleaseValues(DeviceValues* values);

// Same as above, but copies the value bytes back to host memory.
bool Merge(const std::vector<std::string>& paths, int pivots,
           std::vector<MergedRecord>* records, std::string* raw, Stats* stats,
           std::string* err, const TrimOptions* trim = nullptr);

// True once a CUDA call has failed and the device context can no longer be
// used; callers then stay on the CPU path.
bool GpuFailed();

// Device memory ceiling used to reject merges that would not fit; OverBudget()
// reports whether the last failure was caused by it.
void SetMemoryBudget(size_t bytes);
bool OverBudget();

// Pins the staging buffers ahead of the first compaction.
void WarmupStaging(size_t bytes);

}  // namespace gpu_merge

#endif  // LEVELDB_CUDA_GPU_MERGE_H_
