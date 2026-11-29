// Copyright (c) 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// dma_bench measures the DMA paths that the GPU compaction engine can use to
// move SST bytes from a file into GPU-reachable memory.
//
//   ./dma_bench --file=/data/sst.bin --size_mb=512
//   ./dma_bench --file=/data/sst.bin --backend=hostmap
//   ./dma_bench --file=/data/sst.bin --chunk_kb=sweep --depth=4
//
// Every run verifies that the bytes that reached the GPU hash to the same
// value as the file on disk, so a fast-but-wrong transfer cannot be mistaken
// for a win.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda/dma_engine.h"
#include "cuda/gpu_common.h"
#include "table.h"

namespace {

// 表格列宽，按显示宽度计算。
const std::vector<int> kCols{14, 8, 12, 11, 11, 9, 8};

// 无法运行的传输方式，表格下方统一说明。
std::vector<std::string> gNotes;

using leveldb::gpu::ChecksumHost;
using leveldb::gpu::DmaBackend;
using leveldb::gpu::DmaBackendName;
using leveldb::gpu::DmaBackendSupported;
using leveldb::gpu::DmaOptions;
using leveldb::gpu::DmaReader;

uint64_t NowMicros() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

bool MakeFile(const std::string& path, uint64_t size) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::perror("fopen");
    return false;
  }
  const size_t kBlock = 4u << 20;
  std::vector<unsigned char> buf(kBlock);
  uint64_t state = 0x123456789abcdefull;
  uint64_t written = 0;
  while (written < size) {
    const size_t n = static_cast<size_t>(std::min<uint64_t>(kBlock, size - written));
    for (size_t i = 0; i + 8 <= n; i += 8) {
      const uint64_t v = SplitMix64(&state);
      std::memcpy(buf.data() + i, &v, sizeof(v));
    }
    if (std::fwrite(buf.data(), 1, n, f) != n) {
      std::fclose(f);
      return false;
    }
    written += n;
  }
  std::fclose(f);
  return true;
}

uint64_t FileSize(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return 0;
  off_t end = lseek(fd, 0, SEEK_END);
  close(fd);
  return end < 0 ? 0 : static_cast<uint64_t>(end);
}

// Reference checksum, computed with plain read() so it never depends on the
// DMA path under test.
uint64_t ExpectedChecksum(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return 0;
  const size_t kBlock = 4u << 20;
  std::vector<unsigned char> buf(kBlock);
  uint64_t acc = 0;
  for (;;) {
    ssize_t r = read(fd, buf.data(), kBlock);
    if (r < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (r == 0) break;
    acc ^= ChecksumHost(buf.data(), static_cast<size_t>(r));
  }
  close(fd);
  return acc;
}

// Measures plain read() throughput: the CPU-side ceiling for the bounce path.
void BenchPread(const std::string& path, const std::vector<int>& chunk_kbs,
                int depth, bool odirect) {
  for (int kb : chunk_kbs) {
    const size_t chunk = static_cast<size_t>(kb) * 1024;
    std::vector<unsigned char*> bufs(static_cast<size_t>(depth), nullptr);
    for (auto& b : bufs) {
      if (posix_memalign(reinterpret_cast<void**>(&b), 4096, chunk) != 0) return;
    }
    int fd = open(path.c_str(), O_RDONLY | (odirect ? O_DIRECT : 0));
    if (fd < 0) return;
    const uint64_t size = FileSize(path);
    uint64_t off = 0;
    size_t idx = 0;
    uint64_t acc = 0;
    const uint64_t t0 = NowMicros();
    while (off < size) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk, size - off));
      unsigned char* b = bufs[idx % static_cast<size_t>(depth)];
      ssize_t r = pread(fd, b, n, static_cast<off_t>(off));
      if (r <= 0) break;
      acc ^= ChecksumHost(b, static_cast<size_t>(r));
      off += static_cast<uint64_t>(r);
      ++idx;
    }
    const double ms = (NowMicros() - t0) / 1000.0;
    close(fd);
    for (auto* b : bufs) free(b);
    testfmt::Row({odirect ? "系统直读" : "系统读取", std::to_string(kb),
                  testfmt::Num((size / 1e9) / (ms / 1000.0)), "-", "-",
                  testfmt::Num(ms, 1), "-"},
                 kCols, 1);
  }
}

void RunOne(DmaBackend backend, const std::string& path, int kb, int depth,
            bool skip_read, bool odirect, uint64_t expected) {
  DmaOptions opt;
  opt.chunk_bytes = static_cast<size_t>(kb) * 1024;
  opt.depth = depth;
  opt.skip_read = skip_read;
  opt.odirect = odirect;
  std::string err;
  DmaReader* reader = DmaReader::Open(path, backend, opt, &err);
  if (reader == nullptr) {
    gNotes.push_back(std::string(DmaBackendName(backend)) + "：" + err);
    return;
  }
  if (!reader->Run(&err)) {
    testfmt::Row({DmaBackendName(backend), std::to_string(kb), "失败", "-", "-", "-",
                  err},
                 kCols, 1);
    delete reader;
    return;
  }
  const auto& s = reader->stats();
  const double ms = s.wall_micros / 1000.0;
  const double gbps = (s.bytes / 1e9) / (ms / 1000.0);
  const double read_gbps =
      s.read_micros ? (s.bytes / 1e9) / (s.read_micros / 1e6) : 0.0;
  const double copy_gbps =
      s.copy_micros ? (s.bytes / 1e9) / (s.copy_micros / 1e6) : 0.0;
  const bool ok = reader->gpu_checksum() == expected;
  testfmt::Row({DmaBackendName(backend), kb > 0 ? std::to_string(kb) : "-",
                testfmt::Num(gbps), s.read_micros ? testfmt::Num(read_gbps) : "-",
                s.copy_micros ? testfmt::Num(copy_gbps) : "-",
                testfmt::Num(s.wait_micros / 1000.0, 1), ok ? "ok" : "MISMATCH"},
               kCols, 1);
  delete reader;
}

}  // namespace

int main(int argc, char** argv) {
  std::string path = "/home/zws/program/leveldb/test/data/dma.bin";
  uint64_t size_mb = 512;
  std::string backend = "all";
  std::string chunk_spec = "sweep";
  int depth = 4;
  bool skip_read = false;
  bool odirect = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char* name) -> std::string {
      const size_t n = std::strlen(name);
      if (a.rfind(name, 0) == 0) return a.substr(n);
      return std::string();
    };
    std::string v;
    if (!(v = value("--file=")).empty()) path = v;
    else if (!(v = value("--size_mb=")).empty()) size_mb = std::strtoull(v.c_str(), nullptr, 10);
    else if (!(v = value("--backend=")).empty()) backend = v;
    else if (!(v = value("--chunk_kb=")).empty()) chunk_spec = v;
    else if (!(v = value("--depth=")).empty()) depth = std::atoi(v.c_str());
    else if (a == "--skip_read") skip_read = true;
    else if (a == "--odirect") odirect = true;
  }

  int dev = 0;
  GPU_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  GPU_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("设备 %s（%d个SM，显存 %.1f GiB）\n", prop.name, prop.multiProcessorCount,
              prop.totalGlobalMem / 1073741824.0);
  std::fflush(stdout);

  const uint64_t want = size_mb << 20;
  if (FileSize(path) != want) {
    std::printf("generating %s (%" PRIu64 " MiB) ...\n", path.c_str(), size_mb);
    std::fflush(stdout);
    if (!MakeFile(path, want)) return 1;
    GPU_CHECK(cudaDeviceSynchronize());
  }
  const uint64_t expected = ExpectedChecksum(path);

  std::vector<int> chunks;
  if (chunk_spec == "sweep") {
    chunks = {4, 16, 64, 256, 1024, 4096, 8192, 16384};
  } else {
    chunks.push_back(std::atoi(chunk_spec.c_str()));
  }

  std::printf("\n== DMA传输吞吐 ==\n");
  std::printf("文件 %s（%llu MiB），深度 %d\n\n", path.c_str(),
              (unsigned long long)(FileSize(path) >> 20), depth);
  testfmt::Row({"方式", "块KiB", "整体GB/s", "读取GB/s", "拷贝GB/s", "等待ms", "校验"},
               kCols, 1);
  testfmt::Rule(kCols);
  BenchPread(path, chunks, depth, odirect);

  std::vector<DmaBackend> backends;
  if (backend == "all") {
    backends = {DmaBackend::kPinnedBounce, DmaBackend::kHostMap,
                DmaBackend::kCuFile};
  } else if (backend == "pinned") {
    backends = {DmaBackend::kPinnedBounce};
  } else if (backend == "hostmap") {
    backends = {DmaBackend::kHostMap};
  } else if (backend == "cufile") {
    backends = {DmaBackend::kCuFile};
  } else if (backend == "none") {
    backends.clear();
  } else {
    std::fprintf(stderr, "unknown --backend=%s\n", backend.c_str());
    return 1;
  }

  for (DmaBackend b : backends) {
    std::string why;
    if (!DmaBackendSupported(b, &why)) {
      gNotes.push_back(std::string(DmaBackendName(b)) + "：" + why);
      continue;
    }
    if (b == DmaBackend::kHostMap) {
      RunOne(b, path, 0, depth, false, odirect, expected);
    } else {
      for (int kb : chunks) RunOne(b, path, kb, depth, skip_read, odirect, expected);
    }
  }

  std::printf("\n说明：\n");
  const char* kLegend[][2] = {
      {"系统读取", "pread调用，数据由页缓存复制至主机内存，不含显存传输"},
      {"固定内存", "pinned缓冲经PCIe复制至显存，CPU负责读取"},
      {"零拷贝", "GPU直接读取主机文件映射页，无中转缓冲"},
  };
  for (const auto& item : kLegend) {
    std::printf("  %s%s\n", testfmt::PadRight(item[0], 10).c_str(), item[1]);
  }
  std::printf("  整体吞吐为总字节数除以总耗时，读取与拷贝为各阶段单独吞吐\n");
  if (!gNotes.empty()) {
    std::printf("\n不可用的方式：\n");
    for (const std::string& note : gNotes) std::printf("  %s\n", note.c_str());
  }
  if (skip_read) {
    std::printf("\n--skip_read 已启用：仅测量传输路径\n");
  }
  return 0;
}
