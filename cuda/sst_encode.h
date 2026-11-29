// GPU data-block encoder: turns a sorted stream of internal keys + values into
// a LevelDB table (.ldb) whose data blocks, restart arrays and CRCs are all
// produced on the device. Index/metaindex/footer are small and stay on the CPU.
#ifndef LEVELDB_CUDA_SST_ENCODE_H_
#define LEVELDB_CUDA_SST_ENCODE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace leveldb {
class FilterPolicy;
}  // namespace leveldb

namespace gpuenc {

struct EncodeStats {
  double plan_ms = 0;    // host block plan (shared prefixes + boundaries)
  double index_ms = 0;   // host index/metaindex block build
  double alloc_ms = 0;   // device allocation and upload
  double encode_ms = 0;  // device entry encoding
  double crc_ms = 0;     // device restart array + crc32c trailers
  double d2h_ms = 0;     // device to host copy of encoded blocks
  double free_ms = 0;    // device memory release
  double tail_ms = 0;    // metaindex, index and footer placement
  double total_ms = 0;
  size_t file_bytes = 0;
  size_t data_blocks = 0;
};

struct EncodeRecord {
  unsigned long long k0;
  unsigned long long k1;
  unsigned int seq;
  unsigned int type;
  unsigned int val_off;
  unsigned int val_len;
  unsigned int klen;
  unsigned int file_id;
};

// One data block in the device plan. Keys are 24-byte internal keys.
struct RecordBlock {
  unsigned int first;
  unsigned int count;
  unsigned int off;
  unsigned int size;
  unsigned int nrestarts;
  std::string first_key;
  std::string last_key;
};

// Block boundaries and file offsets planned on the device from the merged
// records. `device` owns the per-record plan arrays and must be released with
// ReleaseRecordPlan().
struct RecordPlan {
  std::vector<RecordBlock> blocks;
  unsigned int max_block = 0;
  size_t file_bytes = 0;
  void* device = nullptr;
};

bool BuildRecordPlan(const void* device_records, unsigned int n, int block_size,
                     int restart_interval, RecordPlan* plan, std::string* err);
void ReleaseRecordPlan(RecordPlan* plan);

// Encodes blocks [block_begin, block_end) of a planned table into a pinned
// staging slot. The record and value buffers stay on the device.
bool GpuEncodeTableFromPlan(const RecordPlan& plan, unsigned int block_begin,
                            unsigned int block_end, const void* device_records,
                            const void* device_values, int restart_interval,
                            unsigned char** data, size_t* bytes, int* slot,
                            EncodeStats* stats, std::string* err);

bool GpuEncodeTable(const std::vector<unsigned char>& ikeys,
                    const std::vector<unsigned int>& val_off,
                    const std::vector<unsigned int>& val_len,
                    const std::vector<unsigned char>& values, int block_size,
                    int restart_interval, std::vector<unsigned char>* file_bytes,
                    EncodeStats* stats, std::string* err,
                    const leveldb::FilterPolicy* filter = nullptr);

// Same as GpuEncodeTable(), but the value bytes are read from `device_values`
// instead of being uploaded from host memory. The buffer must stay valid for
// the duration of the call and hold every offset referenced by `val_off`.
bool GpuEncodeTableDevice(const std::vector<unsigned char>& ikeys,
                          const std::vector<unsigned int>& val_off,
                          const std::vector<unsigned int>& val_len,
                          const void* device_values, int block_size,
                          int restart_interval, std::vector<unsigned char>* file_bytes,
                          EncodeStats* stats, std::string* err,
                          const leveldb::FilterPolicy* filter = nullptr);

// Same as GpuEncodeTableDevice(), but the internal keys and the two offset
// arrays are read from caller owned memory, so one compaction can encode many
// output files from a single key buffer without copying.
// Encodes one table into a pinned staging slot owned by this module. The caller
// hands `data` to the writer and must call ReleaseStaged(slot) once the bytes
// have been written. Up to kStagedSlots files can be in flight.
bool GpuEncodeTableStaged(const unsigned char* ikeys, unsigned int n,
                          const unsigned int* val_off,
                          const unsigned int* val_len,
                          const void* device_values, int block_size,
                          int restart_interval, unsigned char** data, size_t* bytes,
                          int* slot, EncodeStats* stats, std::string* err,
                          const leveldb::FilterPolicy* filter = nullptr);
void ReleaseStaged(int slot);

// Allocates and pins the staging slots ahead of the first compaction, so the
// allocation cost does not land on the write path.
void WarmupSlots(size_t bytes);

bool GpuEncodeTableDevicePtr(const unsigned char* ikeys, unsigned int n,
                             const unsigned int* val_off,
                             const unsigned int* val_len,
                             const void* device_values, int block_size,
                             int restart_interval,
                             std::vector<unsigned char>* file_bytes,
                             EncodeStats* stats, std::string* err,
                             const leveldb::FilterPolicy* filter = nullptr);

}  // namespace gpuenc

#endif  // LEVELDB_CUDA_SST_ENCODE_H_
