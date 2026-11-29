// YCSB core workloads for the GPU compaction backend.
//
// The six core workloads are expressed with four percentages (read, update,
// insert, scan); the remaining share is read. Latencies are collected for every
// operation and reported as average, p50 and p99. Single client thread, so the
// numbers describe the storage engine rather than the benchmark driver.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <string>
#include <vector>

#include "leveldb/db.h"
#include "leveldb/env.h"
#include "leveldb/options.h"
#include "leveldb/write_batch.h"

namespace {

struct Options {
  std::string db = "/tmp/ycsb_db";
  std::string workload = "a";
  std::string distribution = "zipfian";
  long long num_keys = 1000000;
  long long ops = 200000;
  int value_size = 100;
  int read_pct = 50;
  int update_pct = 50;
  int insert_pct = 0;
  int scan_pct = 0;
  int scan_len = 100;
  int backend = 0;
  int threads = 1;
  bool load = false;
  bool stats = false;
  int seed = 301;
  size_t write_buffer = 32u << 20;
  size_t max_file_size = 32u << 20;
};

// Builds a 16 byte key: 8 zero bytes then the id in big endian order, so the
// byte order of keys matches the numeric order of the ids.
void MakeKey(long long id, char* out) {
  std::memset(out, 0, 16);
  for (int i = 0; i < 8; ++i) {
    out[15 - i] = static_cast<char>((static_cast<unsigned long long>(id) >> (8 * i)) & 0xff);
  }
}

void MakeValue(long long id, int size, std::string* out) {
  out->assign(static_cast<size_t>(size), 'v');
  for (int i = 0; i < 8 && i < size; ++i) {
    (*out)[i] = static_cast<char>((static_cast<unsigned long long>(id) >> (8 * i)) & 0xff);
  }
}

class Generator {
 public:
  Generator(long long n, const std::string& distribution, int seed) : n_(n), rng_(seed) {
    if (distribution == "zipfian") {
      const double theta = 0.99;
      cdf_.resize(static_cast<size_t>(n));
      double sum = 0.0;
      for (long long i = 0; i < n; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i + 1), theta);
        cdf_[static_cast<size_t>(i)] = sum;
      }
    }
  }

  long long Next(long long limit) {
    if (!cdf_.empty()) {
      const double u = static_cast<double>(rng_() >> 11) * (1.0 / 9007199254740992.0);
      const double target = u * cdf_.back();
      size_t lo = 0, hi = cdf_.size();
      while (lo + 1 < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cdf_[mid] < target) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      return static_cast<long long>(lo) % limit;
    }
    return static_cast<long long>(rng_() % static_cast<unsigned long long>(limit));
  }

 private:
  long long n_;
  std::mt19937_64 rng_;
  std::vector<double> cdf_;
};

double NowMicros() {
  return static_cast<double>(leveldb::Env::Default()->NowMicros());
}

void PrintUsage() {
  std::fprintf(stderr,
               "usage: ycsb_bench --db=PATH [--workload=a..f] [--read=50] [--update=50]\n"
               "       [--insert=0] [--scan=0] [--num=1000000] [--ops=200000]\n"
               "       [--value_size=100] [--distribution=uniform|zipfian]\n"
               "       [--compaction_backend=0|1] [--load] [--stats]\n");
}

bool Parse(Options* o, int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto num = [&](long long* v) { *v = std::atoll(a.c_str() + a.find('=') + 1); };
    if (a.compare(0, 5, "--db=") == 0) {
      o->db = a.substr(5);
    } else if (a.compare(0, 11, "--workload=") == 0) {
      o->workload = a.substr(11);
    } else if (a.compare(0, 14, "--distribution") == 0) {
      o->distribution = a.substr(a.find('=') + 1);
    } else if (a.compare(0, 6, "--num=") == 0) {
      num(&o->num_keys);
    } else if (a.compare(0, 6, "--ops=") == 0) {
      num(&o->ops);
    } else if (a.compare(0, 13, "--value_size=") == 0) {
      long long v = 0;
      num(&v);
      o->value_size = static_cast<int>(v);
    } else if (a.compare(0, 7, "--read=") == 0) {
      long long v = 0;
      num(&v);
      o->read_pct = static_cast<int>(v);
    } else if (a.compare(0, 9, "--update=") == 0) {
      long long v = 0;
      num(&v);
      o->update_pct = static_cast<int>(v);
    } else if (a.compare(0, 9, "--insert=") == 0) {
      long long v = 0;
      num(&v);
      o->insert_pct = static_cast<int>(v);
    } else if (a.compare(0, 7, "--scan=") == 0) {
      long long v = 0;
      num(&v);
      o->scan_pct = static_cast<int>(v);
    } else if (a.compare(0, 11, "--scan_len=") == 0) {
      long long v = 0;
      num(&v);
      o->scan_len = static_cast<int>(v);
    } else if (a.compare(0, 21, "--compaction_backend=") == 0) {
      long long v = 0;
      num(&v);
      o->backend = static_cast<int>(v);
    } else if (a == "--load") {
      o->load = true;
    } else if (a == "--stats") {
      o->stats = true;
    } else if (a.compare(0, 10, "--threads=") == 0) {
      long long v = 0;
      num(&v);
      o->threads = static_cast<int>(v);
    } else if (a.compare(0, 15, "--write_buffer=") == 0) {
      long long v = 0;
      num(&v);
      o->write_buffer = static_cast<size_t>(v);
    } else if (a.compare(0, 7, "--seed=") == 0) {
      long long v = 0;
      num(&v);
      o->seed = static_cast<int>(v);
    } else {
      PrintUsage();
      return false;
    }
  }
  return true;
}

void ApplyWorkload(Options* o) {
  const std::string w = o->workload;
  if (w == "a") {
    o->read_pct = 50;
    o->update_pct = 50;
  } else if (w == "b") {
    o->read_pct = 95;
    o->update_pct = 5;
  } else if (w == "c") {
    o->read_pct = 100;
    o->update_pct = 0;
  } else if (w == "d") {
    o->read_pct = 95;
    o->insert_pct = 5;
  } else if (w == "e") {
    o->read_pct = 0;
    o->update_pct = 0;
    o->insert_pct = 5;
    o->scan_pct = 95;
  } else if (w == "f") {
    o->read_pct = 50;
    o->update_pct = 50;  // read-modify-write, see the Run loop
  } else if (w == "scan") {
    o->read_pct = 0;
    o->update_pct = 0;
    o->insert_pct = 0;
    o->scan_pct = 100;
  }
}

const char* BackendName(int backend) { return backend == 0 ? "cpu" : "gpu"; }

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!Parse(&o, argc, argv)) return 1;
  ApplyWorkload(&o);
  const bool rmw = o.workload == "f";

  leveldb::Options options;
  options.create_if_missing = true;
  options.write_buffer_size = o.write_buffer;
  options.max_file_size = o.max_file_size;
  options.compression = leveldb::kNoCompression;
  options.compaction_backend =
      o.backend == 0 ? leveldb::kCompactionCPU : leveldb::kCompactionGPU;

  leveldb::DB* db = nullptr;
  const leveldb::Status s = leveldb::DB::Open(options, o.db, &db);
  if (!s.ok()) {
    std::fprintf(stderr, "open failed: %s\n", s.ToString().c_str());
    return 1;
  }

  std::string value;
  char key[16];
  if (o.load) {
    const double t0 = NowMicros();
    leveldb::WriteBatch batch;
    for (long long i = 0; i < o.num_keys; ++i) {
      MakeKey(i, key);
      MakeValue(i, o.value_size, &value);
      batch.Put(leveldb::Slice(key, 16), value);
      if (batch.ApproximateSize() > (4u << 20)) {
        const leveldb::Status ws = db->Write(leveldb::WriteOptions(), &batch);
        if (!ws.ok()) {
          std::fprintf(stderr, "load failed: %s\n", ws.ToString().c_str());
          return 1;
        }
        batch.Clear();
      }
    }
    if (batch.ApproximateSize() > 0) db->Write(leveldb::WriteOptions(), &batch);
    const double dt = (NowMicros() - t0) / 1e6;
    std::printf("load: %lld keys, %.3f s, %.0f ops/s\n", o.num_keys, dt, o.num_keys / dt);
    delete db;
    return 0;
  }

  // The insert workload appends keys beyond the loaded range.
  leveldb::ReadOptions ro;
  leveldb::WriteOptions wo;
  const int threads = o.threads > 0 ? o.threads : 1;
  const long long per_thread = o.ops / threads;
  std::vector<std::vector<unsigned int>> lat(static_cast<size_t>(threads));
  std::vector<long long> found(static_cast<size_t>(threads), 0);
  std::vector<long long> scanned(static_cast<size_t>(threads), 0);

  auto run_client = [&](int tid) {
    Generator gen(o.num_keys, o.distribution, o.seed + tid * 17);
    std::vector<unsigned int>& latency = lat[static_cast<size_t>(tid)];
    latency.reserve(static_cast<size_t>(per_thread));
    long long next_insert = o.num_keys + tid;
    char key[16];
    std::string value;
    for (long long i = 0; i < per_thread; ++i) {
      const int r = static_cast<int>(gen.Next(100));
      const double op0 = NowMicros();
      if (r < o.read_pct) {
        const long long id = gen.Next(o.num_keys);
        MakeKey(id, key);
        std::string v;
        if (db->Get(ro, leveldb::Slice(key, 16), &v).ok()) ++found[static_cast<size_t>(tid)];
      } else if (r < o.read_pct + o.update_pct) {
        const long long id = gen.Next(o.num_keys);
        MakeKey(id, key);
        if (rmw) {
          std::string v;
          db->Get(ro, leveldb::Slice(key, 16), &v);
        }
        MakeValue(id, o.value_size, &value);
        db->Put(wo, leveldb::Slice(key, 16), value);
      } else if (r < o.read_pct + o.update_pct + o.insert_pct) {
        MakeKey(next_insert, key);
        next_insert += threads;
        MakeValue(next_insert, o.value_size, &value);
        db->Put(wo, leveldb::Slice(key, 16), value);
      } else {
        const long long id = gen.Next(o.num_keys);
        MakeKey(id, key);
        leveldb::Iterator* it = db->NewIterator(ro);
        int n = 0;
        for (it->Seek(leveldb::Slice(key, 16)); it->Valid() && n < o.scan_len;
             it->Next(), ++n) {
          ++scanned[static_cast<size_t>(tid)];
        }
        delete it;
      }
      latency.push_back(static_cast<unsigned int>(NowMicros() - op0));
    }
  };

  const double t0 = NowMicros();
  if (threads == 1) {
    run_client(0);
  } else {
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) workers.emplace_back(run_client, t);
    for (auto& w : workers) w.join();
  }
  const double dt = (NowMicros() - t0) / 1e6;

  std::vector<unsigned int> latency;
  for (auto& v : lat) latency.insert(latency.end(), v.begin(), v.end());
  std::sort(latency.begin(), latency.end());
  double sum = 0;
  for (unsigned int v : latency) sum += v;
  const double avg = latency.empty() ? 0.0 : sum / static_cast<double>(latency.size());
  const unsigned int p50 = latency.empty() ? 0 : latency[latency.size() / 2];
  const unsigned int p99 =
      latency.empty() ? 0 : latency[static_cast<size_t>(latency.size() * 0.99)];
  const unsigned int pmax = latency.empty() ? 0 : latency.back();

  std::printf("%-8s %-8s %8lld ops  %10.0f ops/s  avg %7.1f us  p50 %4u  p99 %6u  max %7u\n",
              o.workload.c_str(), BackendName(o.backend), o.ops, o.ops / dt, avg, p50, p99,
              pmax);
  if (o.stats) {
    std::string prop;
    if (db->GetProperty("leveldb.stats", &prop)) std::printf("%s\n", prop.c_str());
  }
  long long found_total = 0, scanned_total = 0;
  for (size_t i = 0; i < found.size(); ++i) {
    found_total += found[i];
    scanned_total += scanned[i];
  }
  std::printf("reads found %lld, scanned %lld\n", found_total, scanned_total);
  delete db;
  return 0;
}
