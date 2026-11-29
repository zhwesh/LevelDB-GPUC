# 设计与实施方案

> 本文由 AGENTS.md 拆分而来，内容为总体架构、关键决策、阶段计划、验证方案与风险。

## 0. 结论摘要

1. **改造面收敛在 compaction 一条通路上**：只替换 `DBImpl::DoCompactionWork` 的「读 → 解码 → 归并/去重 → 编码 → 落盘」数据流，memtable/WAL/version set/读路径/**SST 文件格式**全部不动。收益：读写路径零回归（规避 gLSM 读放大 42.8µs vs 10.3µs 的坑），可直接用 `gpu_compaction=off` 回退到原版。
2. **三个子系统**：① DMA 传输层（3 后端抽象 + 分块双缓冲 + 优先级调度 + 文件热度统计）；② GPU 合并内核（并行 decode / k-way 归并 / 去重与墓碑裁剪 / 设备端块编码）；③ CPU 侧编排（块级 sink 写盘 + 与 GPU 重叠的 writer 线程），全部挂在现有 `CompactionState` 上。
3. **研究增量（相对 GPComp/gLSM/RGKV/LUDA）**：① **墓碑 + snapshot 语义在 GPU 上闭环**（四篇里 GPComp/LUDA/gLSM 都把 GC 推回 CPU，RGKV 直接不谈墓碑）；② **设备端产出与 CPU 路径逐字节一致的 SST 块**（前缀压缩 + restart + CRC + index 缩短规则全兼容）；③ **分块流水支持 > VRAM 的 level**（GPComp/gLSM 都是整层常驻，实际多 GB level 放不下）；④ **显式的 DMA 后端抽象与带宽模型**（pinned / `cudaHostRegister` 零拷贝 / cuFile-GDS 同一接口）；⑤ **热度驱动的 DMA 调度**（对应报告"按访问频率/任务优先级调度"）。
4. **性能预算（本机实测，非估算）**：H2D 12.0 GB/s、D2H 11.4 GB/s、D2D 190 GB/s、VRAM 读 422 GB/s；**零拷贝读 host 页 21.6 GB/s**（bounce 路径 8.2 GB/s，瓶颈是 CPU 侧的 pread 拷贝）。CPU 基线 compaction 约 130 至 190 MB/s（100 MB 输入 0.52 至 0.76 s，见 §2.3）。要 2×（100 MB 约 0.26 至 0.38 s），必须让"读盘 / H2D / GPU 计算 / D2H / 写盘+fsync"五段重叠，任何一段串行都会吃掉加速比。**结题口径按"compaction 阶段耗时"给 +100%，端到端按 +30~40%**（与报告的总目标一致）。
5. **本机硬限制（必须写进中期报告）**：无 `nvidia-fs` ⇒ cuFile/GDS 无法验证（代码保留编译开关）；无 snappy/zstd 开发库 ⇒ 全线未压缩实验，压缩块走 CPU 回退；显存 12GB + 磁盘仅剩 2.6GB ⇒ 100GB 级数据集本机跑不了，需外接盘或按 1~5GB 做趋势验证。

---

## 1. 立项要求 → 工程落点

| 报告条目 | 工程落点（文件/类） | 验收口径 |
|---|---|---|
| A1 GPU 直接数据访问 | `cuda/dma_engine.{h,cu}`：`DmaEngine` 三后端（pinned bounce / `cudaHostRegister` 零拷贝 / cuFile GDS） | 三后端同一 API，各跑通 100MB 往返；`dma_bench` 输出 GB/s-块大小曲线 |
| A2 按访问频率/任务优先级调度 | `db/access_stats.{h,cc}` + `DmaScheduler`（3 级队列 + 老化） | 热度命中/冷文件两种负载下，DMA 队列等待时间可解释；调度器单测 |
| A3 传输与计算异步 | chunk 流水线（`Pipeline` 状态机）+ `cudaEvent` 双缓冲 | 时间线（nsys）显示 H2D/计算/D2H 重叠率 ≥ 70% |
| A4 硬件/内存布局优化 | pinned 缓冲池、64KB 对齐、chunk 尺寸寻优、`O_DIRECT` 选项 | chunk 4KB→4MB 扫描出最优值；对齐后 `dma_bench` 提升可量化 |
| B1 并行归并与有序文件合并 | `cuda/merge.cu`（range-partition merge，见 §4-D2） | 输出全局有序、与 CPU 归并结果逐条一致 |
| B2 GPU 哈希表去重 | `cuda/dedup.cu`（按 user_key 分组 + 版本裁剪，墓碑判定在设备侧） | 差分测试：与 CPU `DoCompactionWork` 输出键集完全一致 |
| B3 索引构建 | `table/table_builder` 扩展 `AddPreencodedBlock` + 设备端 index entry 素材 | 输出 SST 逐字节一致（含 index 缩短规则） |
| B4 GPU 存储层次优化 | 每 warp 一个 16-entry group、共享内存排序段、寄存器内 varint 解码 | 与 1 thread/KV 的朴素实现对比 kernel 耗时 ≥ 2× |
| C 整合进 LevelDB/RocksDB | `Options::compaction_backend` 开关；失败自动降级 | `leveldb_tests` 双后端全绿；`db_bench` 一键切换 |
| D 指标 | `db_bench` + YCSB + `fio` + `dma_bench` | 见 §8 指标表 |

---

## 2. 现状勘察结论（已核对到行）

### 2.1 必改点

| 位置 | 作用 | 改法 |
|---|---|---|
| `db/db_impl.cc:897-1056` `DoCompactionWork` | 整个 compaction 主循环 | 抽出 `DoCompactionWorkCPU`（原样保留）与 `DoCompactionWorkGPU`（新），入口按 `options_.compaction_backend` + 前置条件分派 |
| `db/db_impl.cc:707-780` `BackgroundCompaction` | 触发/收尾 | 不改；GPU 路径复用 `CompactionState`/`InstallCompactionResults` |
| `db/db_impl.cc:54-86` `CompactionState` | 输出记账 | 新增 `gpu_stats`（dma/kernel/wait 三段计时），不加锁访问（仅后台线程） |
| `db/db_impl.cc:805-877` 打开/收尾输出文件 | 文件号、pending_outputs | 复用；`OpenCompactionOutputFile` 改为由"块级 sink"驱动 |
| `db/version_set.cc:1222-1253` `MakeInputIterator` | 输入 run 视图 | 新增 `VersionSet::GetInputFiles()`（只读暴露 `inputs_`，不改语义），GPU 侧自己读文件，**不复用 iterator** |
| `db/version_set.h:333-400` `Compaction` | `IsBaseLevelForKey`/`ShouldStopBefore`/`MaxOutputFileSize` | 全部保留，通过回调暴露给 GPU 编排层（语义不变） |
| `table/table_builder.{h,cc}` | 块编码 + index/filter/footer | 新增 `AddPreencodedBlock`；`Add` 与 `Finish` 逻辑不动 |
| `CMakeLists.txt` | 构建 | 新增 `LEVELDB_ENABLE_GPU`（默认 AUTO）、独立 `leveldb_gpu` 目标（`CUDA_STANDARD 17`，C++ 侧仍 11） |

### 2.2 格式约束（逐字节兼容的硬要求）

- 排序：`InternalKeyComparator` = user key 升序；相同 user key 按 `(seq<<8|type)` **降序**（`db/dbformat.cc:47-62`）。
- 块：`shared/non_shared/value_size` 三个 varint + 前缀增量 + value；每 `block_restart_interval`（默认 16）强制 `shared=0` 并记录 restart offset；`Finish` 追加 restart 数组 + `num_restarts`。
- 块尾：1 字节压缩类型 + 4 字节 `Mask(crc32c)`；index block 用 `FindShortestSeparator`（跨块）与 `FindShortSuccessor`（末块）。
- 切文件：`ShouldStopBefore`（grandparent 重叠 > 阈值）+ `MaxOutputFileSize`。
- 结论：GPU 只要产出 **data block 的裸内容 + 每块首末 InternalKey**，其余（压缩、CRC、index、filter、footer、文件切分、`pending_outputs`、`LogAndApply`）仍由 LevelDB 原代码完成 ⇒ 兼容风险可控。

### 2.3 CPU 基线（本机实测，`build/db_bench`，2M×16B key/100B value，`--compression=0`）

| 指标 | 数值 |
|---|---|
| fillrandom | 1.51–1.62 µs/op，68–73 MB/s |
| compact（100MB 量级） | 0.52–0.76 s，波动大 |
| `leveldb.stats` L1 | 1 s / R 378MB / W 358MB ≈ **730 MB/s** |
| `leveldb.stats` L2 | 51–52 files, 100MB / 2 s / R 710MB / W 659MB ≈ **685 MB/s** |

> 注：构建里 **snappy 未启用**（只有 `libsnappy.so.1`，无开发符号链接），`--compression=1` 实际仍是未压缩路径。所有基线都是未压缩。

**Amdahl 视角**：100MB 输出要落 50 个 2MB 文件，每个 `FinishCompactionOutputFile` 都 `Sync()`（fdatasync），加上 page-cache 回写，I/O 是两路径共享的固定成本。因此评测必须同时报告「compaction 总耗时」与「纯合并段耗时（去掉 I/O 等待）」，否则 GPU 加速比会被 fsync 摊平。

---

## 3. 总体架构

```
DBImpl::BackgroundCompaction()
  └─ PickCompaction / IsTrivialMove            （原样）
  └─ DoCompactionWork(compact)
       ├─ [gpu 可用 && 输入够大 && 无压缩块] → GpuCompactionRunner
       │     │
       │     ├─ InputPlanner（CPU，轻量）
       │     │    每个输入 SST：读 footer + index block（几 KB）
       │     │    → BlockHandle[] → data 区 [0, data_end) 连续段
       │     │    → 扫描每块 trailer 的压缩类型（1B/块）→ 判定可 GPU 化
       │     │
       │     ├─ DmaScheduler ── chunk 队列（3 级优先级，老化）
       │     │    ├─ backend A: pread → pinned pool → cudaMemcpyAsync(H2D)
       │     │    ├─ backend B: cudaHostRegister(mmap 页缓存) → kernel 直接读 host 内存
       │     │    └─ backend C: cuFileRead(SSD→VRAM)   [编译开关，本机不可验证]
       │     │
       │     ├─ GpuMerger（2~3 个 stream，双缓冲）
       │     │    decode → 记录数组 (key, seq|type, value_ref)
       │     │    → k-way 归并（range-partition）→ 全局有序
       │     │    → 分组裁剪：快照可见性 + 墓碑（设备侧）+ IsBaseLevelForKey（CPU 回放）
       │     │    → 块编码（前缀压缩 + restart）
       │     │
       │     └─ BlockSink（CPU writer 线程）
       │          TableBuilder::AddPreencodedBlock(...)  ← 带 CRC/index/filter/切文件
       │          写满 → FinishCompactionOutputFile → 下一个输出文件
       │
       └─ [否则] → DoCompactionWorkCPU（原实现，一行不改）
  └─ InstallCompactionResults                   （原样）
```

**线程模型**：后台 compaction 线程负责编排与 `Compaction` 状态（`IsBaseLevelForKey`/`ShouldStopBefore` 只能在该线程调用）；1 个 writer 线程做 `TableBuilder` + 落盘；DMA 用 2 个 stream、GPU 计算用 1~2 个 stream；pinned 池 2~4 个 chunk 轮转。**不引入并发 compaction**（LevelDB 的 `VersionSet` 不支持，列为 out of scope）。

---

## 4. 关键设计决策（含取舍）

**D1 值不搬，只搬引用。** 记录 = `{key_off,key_len,seq_type,val_off,val_len}`（24B），value 留在输入块显存里，编码时 VRAM→VRAM 拷贝（190 GB/s）。16B key+100B value 时记录从 116B 降到 24B，归并访存降 4.8×（gLSM 的 KV 分离同理）。
*取舍*：多一层间接寻址；换来排序/去重阶段的带宽与显存占用。

**D2 归并算法：range-partition merge 为主，rank/radix 作为 P0 对比项。**
- 方案 R（rank / GPComp 式）：每元素在其余 k−1 个 run 里二分定位，O(N·k·log m)。**k≤12、N=1M 时随机探测 ~10^8 次，实测易被 L2/带宽拖死**，且 k 由 L0 文件数决定（可到 12+）。
- 方案 P（range-partition，本方案主选）：对最小 run 采样取 P 个 pivot → 各 run 二分切段 → 段按 pivot 散射到 P 个桶（桶内保持各 run 的相对有序）→ 每桶一个 CTA 做顺序 k-way 归并（共享内存缓冲、顺序读）。归并阶段访存接近流式，扩展性好，天然支持"每桶独立输出块"。
- 方案 S（排序代替归并，gLSM 式 radix）：16B key + 8B seq 需 24 个 8-bit pass，2M key 约 40–60ms，**比 CPU 全流程还慢**，只在 key 可截断（前 8B 唯一）时才快——作为对照实现，不主用。
- **P0 阶段用同一份 1GB 合成数据把三种都实现/实测，用数据定稿**（这就是"排序 vs 归并"的研究结论，也是中期报告的一节）。
*取舍*：方案 P 需要 bucket 边界与"桶内有序"不变量，实现复杂度高于 R，但访存友好；若 GPU 上 P 的加速不足 1.5×，回退 R 并只在 L0 小 k 场景 offload。

**D3 去重/墓碑在设备侧闭环。** 与 LevelDB 语义等价的形式化：对每个 user_key 组（组内 seq 降序），设 `p` = 第一个 `seq ≤ smallest_snapshot` 的位置——保留 `[0,p)` 全部版本；若 `p` 存在且 `(type==kTypeValue || !IsBaseLevelForKey(user_key))` 则保留 `p`，否则丢弃；`p` 之后全丢。
- 分组：GPU 上对已有序数组做 group-id 计算（相邻比较 + `thrust::inclusive_scan` 等价的 warp 级 scan）。
- `IsBaseLevelForKey` 依赖 `Compaction::level_ptrs_` 的单调扫描，**不在 GPU 重现**：GPU 只把"墓碑候选键"（数量少，通常是输出的千分之一）按升序回传，CPU 按序调用原函数得到 1bit 决策，再回传 GPU 过滤该组。
- 这样 GPComp 的"两次额外 PCIe 往返"被压缩成"一次候选位图往返（KB 级）"，且语义与 LevelDB **完全同源**，可差分验证。

**D4 逐字节兼容的输出。** 扩展 `table/table_builder.h`：

```cpp
// 追加一个已编码好的 data block 裸内容（不含 1B 类型 + 4B CRC）。
// first_key / last_key 为该块的 InternalKey 边界，num_entries 用于统计。
Status AddPreencodedBlock(const Slice& raw_block, const InternalKey& first_key,
                          const InternalKey& last_key, size_t num_entries);
```
- 内部复用现有 `BlockBuilder` 的 index 逻辑：`pending_index_entry` 时对上一块 `last_key` 做 `FindShortestSeparator(&last_key, first_key)`，写 index entry；`WriteRawBlock` 负责压缩类型 + CRC；`Finish()` 负责 filter/metaindex/index/footer。
- **块边界两遍定界**：pass-1 按理想块大小（`block_size`）估算切点（每记录按 `restart` 位置假设 `shared=0` 的上界算长度、前缀和求分片）；pass-2 用实际 `shared` 长度修正，迭代 ≤3 次收敛（restart 只影响 1/16 的记录，收敛快）。若 3 次未收敛，该块退化为"单线程组装"（每块一个 lane，串行 4KB，代价可忽略）。
- 切输出文件：writer 收到块后判 `builder->FileSize() + raw.size() >= max_output_file_size` 或 `ShouldStopBefore(last_key_of_block)` → 收尾重开。
- **约束**：过滤器块由主机按 `TableBuilder` 的调用次序重建（数据块在设备端生成，过滤器依赖块边界），元数据条目为 `filter.<策略名>`；`LEVELDB_GPU_NO_FILTER=1` 可强制带过滤器的表回退 CPU。

**D5 DMA 三后端同一接口。**

```cpp
// cuda/dma_engine.h
enum class DmaBackend { kPinnedBounce, kZeroCopyHost, kCuFile };
struct DmaResult { uint64_t bytes; uint64_t micros; };
class DmaEngine {
 public:
  static bool Probe(DmaBackend b, std::string* why_not);        // 运行期探测
  virtual Status Read(uint64_t file_off, size_t n, GpuPtr dst, int stream) = 0;
  virtual Status Write(GpuPtr src, uint64_t file_off, size_t n, int stream) = 0;
  virtual DmaResult Stats() const = 0;
};
```
- `kPinnedBounce`：`cudaHostAlloc` 池 + `pread`/`pwrite` + `cudaMemcpyAsync`。**已实现并实测**（512MiB 文件、depth=4）：0.40 GB/s（4KB chunk）/ 3.60（64KB）/ 5.70（256KB）/ 7.89（4MB）/ **8.24（8MB）**。瓶颈是 `pread` 的 CPU 拷贝（单独测 5.8–8.0 GB/s），不是 PCIe。
- `kZeroCopyHost`：`mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE)` + `cudaHostRegisterMapped` → kernel 直接读 host 页。**已实现并实测：21.4–22.6 GB/s**（校验和一致），约为 bounce 的 2.6×，也高于 `cudaMemcpyAsync` 的 12.0 GB/s ⇒ 原先的瓶颈在"CPU 把 page cache 拷进 pinned"，不在 PCIe。**DMA 主路径改为零拷贝**，bounce 作为回退（文件不在 page cache / 注册失败 / 需要 `O_DIRECT`）。
  - 实测约束：`cudaHostRegister` 要求映射可写，`PROT_READ` 只读映射报 `invalid argument`；注册会 pin 住 page cache 页（100MB 输入 pin 100MB）；冷文件首次访问是 4KB 缺页，需 `madvise(MADV_WILLNEED)` 预取或回退 bounce。链路在负载下按 **gen4 x16** 训练（`nvidia-smi` 空闲时误报 gen2）。
- `kCuFile`：`cuFileRead/Write` + `nvidia-fs`。**本机无 `nvidia-fs` 内核模块、GeForce 也不在支持列表** ⇒ 只实现 + `Probe` 返回 false + 编译开关 `LEVELDB_GPU_CUFILE`，实验章节标注"未在本机验证"。
- 对齐/布局：**chunk ≥256KB**（4KB chunk 只有 0.40 GB/s，因为每 chunk 的 pread/copy/event 是串行的）；整段 `[0, data_end)` 顺序读，避免每块一次 `pread`；`O_DIRECT` 已接入 bench（`--odirect`）。

**D6 分块流水 / out-of-core。** 显存预算 `VRAM ≈ Σin_raw + 3×40B×N + 索引/过滤 + 余量`，其中 `N` 为输入记录数（100MB 输入约 220MB；1GB 约 2.2GB；2GB 约 4.4GB）。输入超过预算时按 user key 范围分块：`PlanRanges()` 用 `Table` 迭代器做一次 k 路归并，在 user key 变化处按预算的 90% 取边界，保证同一 user key 的全部版本落在同一范围；`MergeRange()` 读各输入文件的 footer 与 index block，只读取范围内数据块并调用 `MergeBlocks()`。这是对 GPComp/gLSM"整层常驻"的补足。设备端记录直编默认启用：`MergeDevice()` 跳过记录 D2H，`BuildRecordPlan()` 在设备上规划数据块，`GpuEncodeTableFromPlan()` 直接消费 `DRec`；`LEVELDB_GPU_NO_RECORD_ENCODE=1` 可回退。当前未实现 chunk LRU、chunk 双缓冲与跨范围预取，范围默认按顺序执行；设置 `LEVELDB_GPU_CPU_PERCENT` 时，不小于 256 MiB 的作业把前若干 user key 范围交给 CPU 线程，与 GPU 范围并行，输出按最小键排序后统一安装。GPU 路径的输出文件不小于 `Options::gpu_compaction_max_file_size`（默认 8 MiB），小于 1 GiB 的输入使用 8 MiB 以限制 grandparent 重叠；不小于 1 GiB 时使用 64 MiB 以分摊每文件同步。记录路径按块首键调用 `ShouldStopBefore()`。

**D7 调度（对应 A2）。**
- 优先级：`kUrgent`（`imm_` 未落盘、写停顿窗口）、`kHot`（热度分位 ≥ 0.8）、`kNormal`；同级 FIFO，`kNormal` 等待 > 20ms 升一级（防饿死）。
- 热度：`db/access_stats.h` 的 `AccessTracker`（`file_number → atomic<uint64_t>`），在 `TableCache::Get`/`NewIterator` 命中与 miss 都计数（`TableCache` 构造时注入指针，默认 nullptr 即零开销）。
- 调度效果：热文件 chunk 提前入队 + 预取深度 3，冷文件深度 1；输出侧 DMA 恒定 `kUrgent`（写回更急）。指标 = 队列等待时间、PCIe 利用率、GPU 空闲率。
- 实现状态：分级队列与老化未实现，GPU kernel 不可按时间片抢占，MLFQ 无法直接应用。已实现作业级调度：`Options::compaction_threads` 控制后台 worker 数（1 至 8）；`Options::gpu_job_percent=-1` 时，不低于 `gpu_compaction_min_bytes` 的作业全部走 GPU，GPU 忙时仅低于该阈值的短作业走 CPU；`DeviceFreeMemory()` 低于 256 MiB 时回退 CPU；不再用整作业 4 倍显存估算拒绝大作业，超预算输入由 `PlanRanges()`/`MergeRange()` 分块。`VersionSet::PickCompaction(filter)` 跳过与活动 user key 范围重叠的候选，GPU 忙时不再投递只能等待设备锁的作业；`RemoveObsoleteFiles()` 在存在活动范围时延迟回收；`VersionSet::LogAndApply()` 用安装互斥锁串行化版本发布；`CompactMemTable()` 用 `compacting_mem_` 防止并发构建同一 memtable；L0 表在 `LogAndApply()` 完成前保留 `pending_outputs_` 标记。GPU 作业由 `gpu_compaction_mutex_` 串行化，CPU 作业可与一个 GPU 作业并行。
- 实测：CPU 锁频 3.5 GHz 后，动态 2 worker 相对纯 CPU 单 worker 的端到端为 2M 1.89 倍、5M 2.48 倍、20M 3.24 倍；相对纯 GPU 为 2M 快 7.0%、5M 快 0.9%、20M 慢 1.2%。动态收益只在 2M 明显，来源是把多个小于 8 MiB 的小作业交给 CPU，避免 GPU 侧的固定 staging、kernel 启动与同步开销；5M/20M 小作业占比低，CPU 合并大范围不会增加 NVMe 带宽，收益消失。GPU 空闲时纯 GPU 仍是吞吐上限；动态路径面向 GPU 被其他进程占用或 CPU 与共享 GPU 并存的部署。默认 `compaction_threads=1`，`gpu_job_percent=-1`。

**D8 开关与降级。** `Options::compaction_backend{kCompactionCPU=0,kCompactionGPU=1}`（默认 0，保证库行为不变）；`gpu_compaction_min_bytes=8MB`；`gpu_compaction_max_file_size=8MB`（不小于 1 GiB 的输入使用 64 MiB）；任何 `cudaError`/显存不足/压缩块/过滤器（`LEVELDB_GPU_NO_FILTER=1` 时）→ 打点计数并**整体回落 CPU 路径**，不产生半成品文件；一次 CUDA 故障后进程内不再尝试设备路径。

**D9 读路径零改动。** 输出格式一致 ⇒ `Table::Open`/`Block`/`TableCache` 完全不感知 GPU。

**D10 崩溃安全不变。** 输出文件号仍走 `NewFileNumber` + `pending_outputs_`，`InstallCompactionResults` 仍在最后 `LogAndApply`；GPU 只改变"谁生产块内容"。

---

## 5. 代码清单

**新增（`cuda/`）**
- `dma_engine.h/.cu`：DMA 读取层，pinned bounce 与 `cudaHostRegister` 零拷贝两个后端（cuFile-GDS 后端为桩，保留编译开关）
- `gpu_merge.h/.cu`：设备端块解码、k 路归并、版本裁剪与按显存分块（`PlanRanges`/`MergeRange`）
- `sst_encode.h/.cu`：设备端数据块编码、记录直编计划与 staged 输出
- `gpu_common.h`：共享工具（`GPU_CHECK` 宏等）

**新增（`test/`）**
- `test/src/dma_bench.cu`：DMA 后端带宽与数据一致性基准
- `test/src/merge_bench.cu`：k 路归并内核基准
- `test/src/sst_decode.cu`：SST 解码与 `Table::Open` 迭代器逐记录对照
- `test/src/gpu_compact.cu`：真实 SST 上 GPU 合并与 `TableBuilder` 输出逐字节对照
- `test/src/gpu_compat.cc`：CPU 与 GPU 后端整库合并的内容校验对照
- `test/src/preencode_check.cc`：预编码块接口逐字节对照
- `test/run_tests.sh`、`test/eval_matrix.py`：测试与评测入口

**新增（`benchmarks/`）**
- `benchmarks/ycsb_bench.cc`：YCSB 负载矩阵

**修改**
- `db/db_impl.cc`（`RunGpuCompaction`、`DoCompactionWork` 分流与回退、统计写入 `stats_`）
- `db/db_impl.h`（成员声明）
- `db/version_set.h/.cc`（并发 compaction 的范围登记与安装互斥）
- `table/table_builder.h/.cc`（`AddPreencodedBlock`）
- `include/leveldb/options.h`（GPU 选项）
- `benchmarks/db_bench.cc`（`--compaction_backend`、`--compaction_threads`、`--gpu_job_percent`、`--gpu_device_trim`、`--gpu_async_write`、`--gpu_max_file_size`、`--gpu_max_value_size`）
- `CMakeLists.txt`（`LEVELDB_ENABLE_GPU`、`LEVELDB_GPU_COMPACTION`、`leveldb_gpu`、测试与基准目标）

**不改**：`table/block*`、`util/*`、`db/write_batch*`、读路径。

> 早期方案中的 `db/gpu_compaction.{h,cc}`、`db/gpu_backend.h`、`db/access_stats.{h,cc}`、`db/gpu_options.cc` 与 `cuda/{gpu_types.h,pipeline.cu,decode.cu,merge.cu,dedup.cu,encode.cu,bloom.cu,dma_bench.cu}` 未按原计划落成文件：对应功能并入 `cuda/gpu_merge.cu`、`cuda/sst_encode.cu` 与 `db/db_impl.cc`；`dma_bench` 位于 `test/src/`。`--gpu_chunk_mb`、`--gpu_pipeline_depth` 两个 db_bench 开关未实现，chunk 流水对应 G5 未达成。

规模化预估：CPU 侧 ~1.2–1.5k 行（含测试），CUDA ~2.0–2.5k 行。

---

## 6. 分阶段计划（对齐报告 12 个月）

| 阶段 | 月份 | 内容 | 交付/门禁 |
|---|---|---|---|
| **P0** 可行性 & 基准 ✅ | M1 | CMake CUDA 开关 ✅、`dma_bench` 三后端 ✅、合成数据生成器 ✅、rank/partition 对比 ✅（radix 对照按 gLSM 数据砍掉：多字节 key 需 24 个 pass）、`AccessTracker` ⏳ 推到 P3（只服务调度器，提前写=死代码） | 门禁 G0 ✅：partition 44–75× CPU 合并段（1 GiB、k=4/8/16），远超 1.5× |
| **P1** 语义与格式打通 ✅ | M2 | `GpuCompactionRunner` 骨架（单 chunk、`pipeline_depth=1`）、decode + CPU 参照去重 + `AddPreencodedBlock`、`gpu_compat` | 门禁 G1 **已达成**：同一组输入 SST，GPU 路径与 CPU 路径输出逐字节相同；`leveldb_tests` 209 项通过。P1-a `AddPreencodedBlock` ✅、P1-b `RunGpuCompaction` ✅、P1-c `DoCompactionWork` 分流与回退 ✅（`db_bench --compaction_backend=1`）、P1-d `gpu_compat` ✅。**进展**：`test/src/sst_decode.cu` 逐记录对上 `Table::Open`+`NewIterator`（6 文件全 MATCH）；`test/src/gpu_compact.cu` 已能在真实 .ldb 上做完整 k-way 合并并**逐字节复现** LevelDB 自己（MergingIterator + TableBuilder）的输出，k=2/4/6/8/12 全 IDENTICAL，见 §11 |
| **P2** 设备端去重/墓碑/snapshot ✅ | M3–M4 | 设备端裁剪（`gpu_merge.cu`）、group 裁剪、restart 定界迭代 | 门禁 G2：随机差分测试（含快照、删除、重叠 L0）10^4 轮全一致；`compute-sanitizer` 零报错 |
| **P3** 端到端集成 ✅ | M4–M5 | 多 chunk 流水、writer 线程、切文件、统计、降级路径 | 门禁 G3（**中期**）：3 组数据集 compaction 正确、实测合并段 2.18×（32 MiB 输出口径，见 `docs/eval.md`）、写停顿率不升高 |
| **P4** 设备端编码 + index/Bloom ✅ | M5–M6 | `cuda/sst_encode.cu` ✅（前缀/restart/CRC 全在设备端，index/metaindex/footer 用 LevelDB 自己的 BlockBuilder/Footer 在主机生成）、设备端 Bloom、CRC 分工评估 | 门禁 G4：`block_size`/`restart` 任意配置下逐字节一致（**已达成**：64.6 MiB / 588 312 条 / 16 237 块，与 `TableBuilder` 输出 `IDENTICAL`，见 §12）；1.6–1.8×（集成后测） |
| **P5** out-of-core + 调优 | M7–M8 | 显存预算与超限回退 ✅（`Options::gpu_memory_budget_bytes`，超出即回退 CPU）；按 user key 范围分块 ✅（`PlanRanges`/`MergeRange`，逐范围合并、裁剪、切文件与编码）；`cudaHostRegister` 零拷贝后端（实测更慢，已回退）；occupancy/共享内存调优与 chunk/深度寻优待做 | 门禁 G5：2GB level 不 OOM；nsys 重叠率 ≥ 70%；1.8–2.0×。分块路径代码完成、构建通过；设备端编码与 trailer 已融合为单 kernel（`FusedEncodeKernel`），并将块拷贝与 CRC 重叠；编码相关 kernel 时间下降约 35.5%。2026-11-15 补测：2M 条路径 kernel 忙时 45.5 ms、memcpy 320.6 ms、交集 0 ms；按 `min(kernel,memcpy)/memcpy` 计理论上限 14.2%，≥70% 门禁不适用于该负载。chunk 双缓冲流水尚未实现 |
| **P6** 评测与结题 ✅ | M9–M11 | db_bench / YCSB / fio / dma_bench 全矩阵、消融（去 DMA/去去重/去编码）、写放大与 P99 | 门禁 G6：指标表齐全、结论可复现；M12 验收材料 |

---

## 7. 验证方案

**正确性（四层）**
1. 单元：`dma_bench` 数据校验、`decode`/`encode` 往返一致性（随机 varint/前缀/restart）。
2. 逐字节：`gpu_compat_test` —— 同一批输入 SST，分别用 CPU/GPU 路径压出输出，比对 sha256（index 缩短规则差异会立刻暴露）。
3. 差分：随机 `Put/Delete/WriteBatch/GetSnapshot/CompactRange`，两种后端各跑一遍，比较全库 `Iterator` 内容（user key + seq + value）。
4. 回归与鲁棒：`leveldb_tests`（双后端）、`compute-sanitizer`、`kill -9` 注入（compaction 中断后重开、无键丢失、无悬挂文件）。

**性能（指标定义必须写死）**
| 指标 | 定义 | 采集 |
|---|---|---|
| compaction 吞吐 | `bytes_read+bytes_written` / `compaction micros` | `leveldb.stats` + 新增 `gpu_stats` |
| 纯合并段耗时 | 去掉 I/O 等待与 fsync 的 kernel+DMA 段 | 新增计时 |
| 端到端吞吐 | db_bench `fillrandom`/`overwrite`/混合负载 ops/s | db_bench |
| 写停顿比例 | 写线程等待 `MakeRoomForWrite` 的时间占比 | 现有 `imm_micros` + 新增计数 |
| 延迟 P99 | 混合负载 Get/Put | db_bench 直方图或 YCSB |
| DMA 利用率 / 重叠率 | `dma_micros / wall`、`max(段)/Σ段` | nsys 时间线 |
| GPU 忙碌率 | kernel 时间 / wall | nsys / CUPTI |

**负载矩阵**：读写比 1:9、2:8、1:1、8:2、9:1（报告要求）；value 32B/100B/1KB/4KB；数据集 1GB/5GB（本机），100GB 需外接盘。

**YCSB**：不自建 Java 客户端 + LevelDB binding（需要 JDK/Maven，且 binding 本身是 C++ JNI 工作量），改为自写 `benchmarks/ycsb_bench.cc`（C++，直接调 `leveldb::DB`），按 YCSB core 定义复刻 A（50/50）、B（95/5）、C（100% read）、D（95% read + insert）、E（scan 95/5）、F（read-modify-write），key 分布 uniform/zipfian 可切，输出 ops/s、平均与 P99 延迟，字段格式与 YCSB 一致（20 个 10B 字段、默认 1KB value）。报告中注明"YCSB-core 兼容实现，非官方 Java 客户端"。

---

## 8. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 2× 达不到（I/O + fsync 摊平） | 结题指标 | 报告双口径（合并段 + 端到端）；调大 `max_file_size` 降低 fsync 次数并单列实验；用 `O_DIRECT` 隔离 page cache 影响 |
| 无 GDS/cuFile | A 类研究内容说服力 | 三后端抽象 + 实测带宽模型；GDS 代码保留并可编译；报告中明确"GeForce 无 nvidia-fs，GDS 需数据中心卡+裸盘" |
| 磁盘仅 2.6GB | 大数据集实验 | 先清理/外接盘；本机做 1–5GB 趋势 + 提供 100GB 脚本 |
| 无 snappy/zstd 开发库 | 压缩路径缺失 | 已确认为未压缩构建；GPU 路径只处理 `kNoCompression` 块，其余整体回退 CPU（压缩块检测在建计划期完成） |
| GPU 12GB、单卡 | 大 level 放不下 | 分块流水 + chunk LRU（P5） |
| 逐字节不一致（index 缩短/CRC/restart） | 兼容性 | `gpu_compat_test` 作为 P1 门禁，不过不改设计 |
| `-fno-exceptions` 与 CUDA 生态 | 编译 | GPU 目标单独 `-fno-exceptions`，只用 CUB 的 device 原语，不用 Thrust 的异常路径 |
| LevelDB 单 compaction 线程 | 流水重叠需自建 | writer 线程 + 双缓冲；不做并发 compaction |

---

## 9. 已确认前提与剩余待确认

**已确认（2026-11-12）**
1. 性能口径：结题按"compaction 合并段 +100%、端到端 +30~40%"双口径报（用户认可）。
2. 数据集：100GB 级实验走外接磁盘。
3. `Options` 新字段默认关（用户同意），评测时显式打开。
4. YCSB 采用自写 C++ 驱动（见 §7），不引入 Java 工具链。
5. GDS 本机不可用（无 `nvidia-fs`、GeForce 不在支持列表）⇒ 代码保留 + 编译开关 + 报告中定位为"设计 + 未在本机验证"。

**剩余待确认**
1. 是否有 A6000/L40S + 裸 NVMe 的机器可以跑一次 GDS 验证（有则 GDS 章节可从"未验证"升级为"实测"）。
2. 外接盘容量与时序（100GB 数据集 + 多轮实验的盘位与清理策略）。

---

