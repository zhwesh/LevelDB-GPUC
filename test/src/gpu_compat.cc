// Compares two copies of the same database after a full compaction: one copy
// uses the CPU compaction backend, the other requests the GPU backend. The
// comparison covers every user key and value in the database.

#include <cstdio>
#include <cstdlib>

#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "leveldb/db.h"
#include "leveldb/filter_policy.h"
#include "leveldb/options.h"
#include "leveldb/status.h"
#include "table.h"

namespace {

// FNV-1a over the concatenation of all keys and values.
struct Fnv {
  unsigned long long h = 1469598103934665603ull;
  void Add(const char* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<unsigned char>(data[i]);
      h *= 1099511628211ull;
    }
  }
};

struct ScanResult {
  unsigned long long records = 0;
  unsigned long long bytes = 0;
  unsigned long long hash = 0;
  bool ok = false;
  std::string error;
};

ScanResult Scan(leveldb::DB* db) {
  ScanResult r;
  leveldb::ReadOptions ro;
  ro.verify_checksums = true;
  std::unique_ptr<leveldb::Iterator> it(db->NewIterator(ro));
  Fnv fnv;
  for (it->SeekToFirst(); it->Valid(); it->Next()) {
    const leveldb::Slice k = it->key();
    const leveldb::Slice v = it->value();
    fnv.Add(k.data(), k.size());
    fnv.Add(v.data(), v.size());
    ++r.records;
    r.bytes += k.size() + v.size();
  }
  if (!it->status().ok()) {
    r.error = it->status().ToString();
    return r;
  }
  r.hash = fnv.h;
  r.ok = true;
  return r;
}

// Counts the output tables the GPU backend reported in the database log.
unsigned long long CountGpuTables(const std::string& dbname) {
  const std::string path = dbname + "/LOG";
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return 0;
  unsigned long long count = 0;
  char line[4096];
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::strstr(line, "(gpu)") != nullptr) ++count;
  }
  std::fclose(f);
  return count;
}

bool Compact(const std::string& dbname, leveldb::CompactionBackend backend,
             int bloom_bits, int compaction_threads, int max_value_size,
             ScanResult* out, std::string* err) {
  leveldb::Options options;
  options.create_if_missing = false;
  options.compression = leveldb::kNoCompression;
  options.compaction_backend = backend;
  options.compaction_threads = compaction_threads;
  options.gpu_compaction_max_value_size =
      static_cast<size_t>(max_value_size);
  if (bloom_bits > 0) {
    options.filter_policy = leveldb::NewBloomFilterPolicy(bloom_bits);
  }
  leveldb::DB* db = nullptr;
  leveldb::Status s = leveldb::DB::Open(options, dbname, &db);
  if (!s.ok()) {
    *err = "open " + dbname + ": " + s.ToString();
    return false;
  }
  db->CompactRange(nullptr, nullptr);
  *out = Scan(db);
  delete db;
  delete options.filter_policy;
  if (!out->ok) {
    *err = "scan " + dbname + ": " + out->error;
    return false;
  }
  return true;
}

}  // namespace

namespace {

// Prints the call stack on a fatal signal. The crash this guards against only
// reproduces outside a debugger, so the stack has to be captured in-process.
void CrashHandler(int sig) {
  void* frames[64];
  const int n = backtrace(frames, 64);
  std::fprintf(stderr, "fatal signal %d\n", sig);
  backtrace_symbols_fd(frames, n, 2);
  _exit(128 + sig);
}

}  // namespace

int main(int argc, char** argv) {
  signal(SIGSEGV, CrashHandler);
  signal(SIGABRT, CrashHandler);
  std::string db_cpu;
  std::string db_gpu;
  int bloom_bits = 0;
  int compaction_threads = 1;
  int max_value_size = 1024;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strncmp(a, "--db_cpu=", 9) == 0) {
      db_cpu = a + 9;
    } else if (std::strncmp(a, "--db_gpu=", 9) == 0) {
      db_gpu = a + 9;
    } else if (std::strncmp(a, "--bloom_bits=", 13) == 0) {
      bloom_bits = std::atoi(a + 13);
    } else if (std::strncmp(a, "--compaction_threads=", 21) == 0) {
      compaction_threads = std::atoi(a + 21);
    } else if (std::strncmp(a, "--gpu_max_value_size=", 21) == 0) {
      max_value_size = std::atoi(a + 21);
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", a);
      return 2;
    }
  }
  if (db_cpu.empty() || db_gpu.empty()) {
    std::fprintf(stderr,
                 "usage: gpu_compat --db_cpu=DIR --db_gpu=DIR [--bloom_bits=N]\n"
                 "                    [--compaction_threads=N]\n"
                 "                    [--gpu_max_value_size=N]\n"
                 "Both directories must hold the same records; the tool runs a\n"
                 "full compaction on each and compares every key and value.\n");
    return 2;
  }

  std::printf("== 合并结果一致性 ==\n");
  const std::vector<int> widths = {12, 12, 14, 20};
  testfmt::Row({"路径", "记录数", "字节数", "内容校验值"}, widths, 1);
  testfmt::Rule(widths);

  ScanResult cpu;
  ScanResult gpu;
  std::string err;
  if (!Compact(db_cpu, leveldb::kCompactionCPU, bloom_bits, 1, max_value_size,
               &cpu, &err) ||
      !Compact(db_gpu, leveldb::kCompactionGPU, bloom_bits, compaction_threads,
               max_value_size, &gpu, &err)) {
    std::fprintf(stderr, "FAILED: %s\n", err.c_str());
    return 1;
  }
  const unsigned long long gpu_tables = CountGpuTables(db_gpu);

  char hash_cpu[32];
  char hash_gpu[32];
  std::snprintf(hash_cpu, sizeof(hash_cpu), "%016llx", cpu.hash);
  std::snprintf(hash_gpu, sizeof(hash_gpu), "%016llx", gpu.hash);
  testfmt::Row({"CPU后端", std::to_string(cpu.records),
                std::to_string(cpu.bytes), hash_cpu},
               widths, 1);
  testfmt::Row({"GPU后端", std::to_string(gpu.records),
                std::to_string(gpu.bytes), hash_gpu},
               widths, 1);
  testfmt::Rule(widths);

  const bool same = cpu.records == gpu.records && cpu.bytes == gpu.bytes &&
                    cpu.hash == gpu.hash;
  std::printf("GPU后端生成的表数量：%llu\n", gpu_tables);
  std::printf("说明：两条路径各自对同一份记录做全量合并；校验值覆盖全部键与值。\n");
  if (!same) {
    std::printf("MISMATCH\n");
    return 1;
  }
  if (gpu_tables == 0) {
    std::printf("GPU_WAS_NOT_USED\n");
    return 1;
  }
  std::printf("IDENTICAL\n");
  return 0;
}
