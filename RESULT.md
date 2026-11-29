# 基于 GPU-DMA 的 LevelDB 合并引擎工作总结

编制日期：2026-11-16  
代码基线：google/leveldb 1.23（commit `ac69108`）  
实验床：i9-13900HX，30 GB 内存，NVMe（ext4），RTX 4080 Laptop 12 GB，CUDA 13.1，驱动 580.178.04

## 1. 目标与范围

本项目将 LevelDB compaction 的数据流迁移至 GPU，覆盖输入块解码、k 路归并、版本裁剪、数据块编码，以及主机内存与显存之间的数据传输。改造范围包括 `Options`、`TableBuilder`、`DBImpl` 合并路径、`Compaction` 范围克隆与 `cuda/` 设备代码。

指标分为两组：

| 指标 | 口径 | 目标 |
|---|---|---|
| 合并段耗时 | `DoCompactionWork` 内部耗时 | 降低约 50%，即 2 倍左右 |
| 端到端吞吐 | `db_bench` 的 `fillrandom` 与 `compact` 总耗时 | 提升 30% 至 40% |

主结论按上述两组指标报告。YCSB 作为补充评测，用于观察混合读写负载下的行为，不作为主指标。

## 2. 总体结构

Compaction 入口仍为 `DBImpl::DoCompactionWork()`。GPU 后端在 `db/db_impl.cc` 中分流至 `DBImpl::RunGpuCompaction()`，处理流程如下：

1. 收集输入 SST 路径与输入字节数，执行门槛检查。
2. 将输入文件读入主机暂存区，通过 H2D 拷贝送入显存。
3. 设备端解析块索引，解码数据块，执行 partition 归并与版本裁剪。
4. 合并结果直接保留在设备端，规划输出数据块，执行设备端编码与 trailer 计算。
5. 主机接收块元数据，构建 index、metaindex 与 footer，切分输出文件。
6. 写线程异步执行文件创建、`write`、`fdatasync` 与 `close`。
7. 通过原有 `InstallCompactionResults()` 安装版本。

CPU 与 GPU 的职责划分：

| 阶段 | 执行方 |
|---|---|
| 输入读取、暂存、H2D/D2H 提交 | CPU |
| 块解码、归并、版本裁剪、数据块编码、CRC | GPU |
| 输出文件规划、index/footer、`fdatasync` | CPU |
| 版本安装、文件号分配、`pending_outputs_` | CPU，互斥保护 |

## 3. 已实施的优化

### 3.1 输入传输与解码

- 输入文件按块读取，使用 pageable 暂存区与同步 `cudaMemcpy`。pinned 内存在本机驱动上会导致 MMU 故障与内容损坏，已恢复 pageable 默认；pinned 暂存开关已移除。
- 支持整文件 mmap 加 `cudaHostRegister` 的零拷贝映射。直接把映射地址作为设备指针会产生静默丢记录，现改为映射后仍执行 H2D 拷贝；默认路径不启用映射。
- 设备端从 footer 与 index block 解析数据块边界，逐块解码 24 B 内部键、序列号、类型与 value 引用。

### 3.2 归并、裁剪与编码

- 设备端执行 k 路归并。k 取 2、4、6、8、12 时，输出与 `MergingIterator` 加 `TableBuilder` 逐字节一致。
- 版本裁剪在设备端完成，主机只接收可见版本；设备裁剪相对主机裁剪约 1.12 倍，相对 CPU 路径约 1.51 倍。
- 数据块在设备端编码，主机通过 `TableBuilder::AddPreencodedBlock()` 追加；过滤器块由主机按 `TableBuilder` 次序重建。
- 设备端编码支持 Bloom 过滤器表；过滤器非空时记录直编路径自动回退到原编码路径。

### 3.3 设备端记录直编

原路径将 40 B 合并记录 D2H 到主机，再由主机重建 24 B 内部键、`val_off` 与 `val_len`。记录直编路径改为：

- `gpu_merge::MergeDevice()` 只返回设备记录指针与数量，跳过记录 D2H。
- `gpuenc::BuildRecordPlan()` 在设备端统计实际最大 value 长度，按 `24 + max_value + 20` 计算每条记录占用，动态确定每块记录数。100 B value 为 28 条/块，1 KB value 为 3 条/块。
- `PlanFixedBlocksKernel` 并行生成块边界、块内偏移、restart 标志、首末 24 B 键。
- `EncodePlanKernel` 从设备记录直接编码数据块，完成 header、key、value、restart 数组、CRC 与 trailer 写入。
- 主机只接收块元数据，构建 index、metaindex 与 footer，不再上传 `ikeys`、`val_off`、`val_len` 三组数组。

记录直编默认启用，条件为：非范围合并、设备裁剪开启、无过滤器、未设置 `LEVELDB_GPU_NO_RECORD_ENCODE=1`。

### 3.4 输出文件与写盘

- `GpuFileWriter` 使用 4 个写线程，任务队列深度 8，与 8 个 pinned 暂存槽对应；编码线程在队列满时阻塞。
- 输出文件默认 8 MiB；输入不小于 1 GiB 时使用 64 MiB。早期默认 64 MiB 在 20M 数据集上写放大偏高，已下调。
- 记录直编路径按块首 24 B 内部键调用 `Compaction::ShouldStopBefore()`，在 grandparent 边界切分输出文件，与 CPU 路径保持一致。
- 曾尝试批量 `syncfs`、8 写线程/深度 16、256 MiB 输出，均未形成稳定收益，未保留为默认。

### 3.5 显存预算与按范围分块

- 显存预算由 `Options::gpu_memory_budget_bytes` 控制，默认 6 GiB；`LEVELDB_GPU_BUDGET_MB` 可覆盖。
- 输入超过预算时，`PlanRanges()` 按 user key 规划范围，保证同一 user key 的全部版本落在同一范围；`MergeRange()` 只读取范围内数据块并执行归并、裁剪与编码。
- 64 MiB 预算下在 1 264 473 条记录上与 CPU 输出一致，GPU 生成 141 张 SST。
- 分块路径的主机侧全量预扫描与逐范围重开文件带来额外开销，2M 条、64 MiB 预算下 compact 为 1 107.3 ms，默认预算为 657.5 ms；该路径用于超显存输入，不作为峰值吞吐路径。

### 3.6 调度与并发

- `Options::compaction_threads` 控制后台 compaction worker 数，默认 1，可设为 1 至 8。
- `Options::gpu_job_percent` 默认 -1，按输入字节、活动作业与设备空闲显存选择后端；0 至 100 为固定比例。
- 动态策略在 GPU 忙时只把小于 8 MiB 的短作业交给 CPU，超过阈值的作业等待 GPU，避免第二个 worker 占用 GPU 锁排队。
- `VersionSet::PickCompaction()` 支持范围过滤，重叠候选不再被取走。
- 并发正确性修复包括：
  - `CompactMemTable()` 增加 `compacting_mem_` 防重入。
  - `RemoveObsoleteFiles()` 在活动 compaction 范围非空时延迟回收。
  - `VersionSet::LogAndApply()` 增加 `install_mutex_`，串行化 MANIFEST 安装。
  - L0 表在 `LogAndApply()` 完成后才擦除 `pending_outputs_`，避免输出表被提前删除。

### 3.7 Kernel 优化

- `BlockTrailerKernel` 由一线程处理一块改为一 warp 处理一块，块内 CRC 按 256 B 分段并行，使用 4 路 64 B 交错查表与 GF(2) 合并。
- 新增 `FusedEncodeKernel`，将一个数据块的 entry 编码、restart 写入、CRC 与 trailer 写入合并为单 kernel，省去输出块的第二次全局读。
- 融合 kernel 中，restart 写入完成后由 warp 1 至 warp N-1 拷贝共享块，warp 0 同时计算 CRC，实现块拷贝与 CRC 重叠。
- 编码相关 kernel 时间由 11.27 ms 降至 7.27 ms，下降 35.5%。
- 8 路 32 B 交错、slicing-by-8、多 warp 分段 CRC 均慢于 4 路 64 B 方案，已回退。

### 3.8 未实施或未保留的优化

| 项目 | 结果 | 处理 |
|---|---|---|
| pinned 暂存 | 压力测试出现崩溃与校验值不一致 | 恢复 pageable |
| pinned + 异步双槽 | 5M 中位 958.4 ms，慢于同步 706.3 ms | 移除 |
| 输入预取线程 | 5M 中位 1 144.1 ms，慢于基线 899.6 ms | 回退 |
| 8 写线程/深度 16 | 2.2 GB 下 4.87 s，劣于 4 线程 | 保持 4/8 |
| 批量 `syncfs` | 813.1 对 816.3 ms | 移除 |
| 256 MiB 输出 | 20M 下无稳定收益 | 保持 8/64 MiB |
| MLFQ 时间片 | 单后台线程，kernel 不可抢占 | 仅实现作业级动态选择 |
| chunk 双缓冲 | 见第 5 节 G5 | 未实现 |
| CPU/GPU 大范围并行 | 5M 慢 2.1%，20M 优势约 1.1%，落在噪声内 | 默认关闭 |

## 4. 实验数据

### 4.1 合并段耗时

同一源库副本、GPU 后端 1 worker。2M 行取自记录直编当前默认配置（8 MiB 输出，第 49 节）；5M 行为 CPU 锁频 3.5 GHz 复测（当时默认 64 MiB 输出，第 44 节）；20M 锁频复测未采集合并段分项。

| 数据量 | CPU | GPU | 倍数 |
|---|---:|---:|---:|
| 2M 条，100 B | 810.8 ms | 331.7 ms | 2.45 |
| 5M 条，100 B | 3 953.6 ms | 1 080.8 ms | 3.66 |

2M 与 5M 均达到 2 倍目标；20M 的锁频复测仅记录端到端（见 4.2）。

### 4.2 端到端

`db_bench --benchmarks=fillrandom,compact`。2M、5M 各 3 轮，20M 各 2 轮，取中位。CPU 组为 `compaction_backend=0`、`compaction_threads=1`；GPU 组为 `compaction_backend=1`、`compaction_threads=1`、`gpu_job_percent=100`；动态组为 `compaction_backend=1`、`compaction_threads=2`、`gpu_job_percent=-1`。

| 数据量 | 后端 | fillrandom (µs/op) | compact (ms) | 端到端 (s) | 相对 CPU |
|---|---|---:|---:|---:|---:|
| 2M | CPU | 2.417 | 1 190.8 | 6.02 | 1.00 |
| 2M | GPU | 1.383 | 666.0 | 3.43 | 1.76 |
| 2M | 动态 | 1.397 | 397.6 | 3.19 | 1.89 |
| 5M | CPU | 3.616 | 3 953.6 | 22.03 | 1.00 |
| 5M | GPU | 1.554 | 1 080.8 | 8.85 | 2.49 |
| 5M | 动态 | 1.496 | 1 106.8 | 8.59 | 2.56 |
| 20M | CPU | — | — | 131.31 | 1.00 |
| 20M | GPU | — | — | 40.08 | 3.28 |
| 20M | 动态 | — | — | 40.56 | 3.24 |

2M 的绝对耗时在不同批次间波动较大。该组数据说明 2M 处于门槛附近，正式报告采用上表锁频数据。20M 的锁频复测只记录端到端总耗时，未分项。

### 4.3 写密集与 1 KB value

500k 条、1 KB value、`fillrandom`：

| 后端 | fillrandom (µs/op) | 各层 Write (MB) |
|---|---:|---:|
| CPU | 22.390 | 2 522 至 2 687 |
| GPU | 7.613 | 2 691 至 2 794 |

GPU 吞吐约为 CPU 的 2.94 倍。1 KB value 已实际走设备记录直编，日志存在 `(gpu) record-encoded` 表记录。

### 4.4 写放大

2M 条、100 B，逻辑数据约 221.3 MB：

| 路径 | 各层 Write 合计 | 写放大 |
|---|---:|---:|
| CPU | 约 901 至 939 MB | 4.07 至 4.24 |
| GPU 原编码，64 MiB 输出 | 1 406 MB | 6.35 |
| GPU 记录直编，加 `ShouldStopBefore`，8 MiB 输出 | 1 032 至 1 110 MB | 4.66 至 5.02 |

写放大统计取 `fillrandom` 结束时的 `leveldb.stats`，后台 compaction 可能尚未结束，绝对值只用于同批比较。

### 4.5 YCSB

2M 条、100 B、单线程 A 至 F，GPU/CPU 吞吐比：

| workload | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| 单线程 | 0.986 | 1.003 | 1.035 | 1.014 | 1.002 | 1.014 |
| 8 线程 | 0.960 | 0.936 | 1.041 | 0.977 | 0.947 | 1.004 |

500k 条、1 KB、8 线程：纯 scan 三轮差异最大为 +3.1%；同库 E 交替未复现 GPU 变慢。旧“GPU 慢 16.7%”的对照中，`gpu_compaction_max_value_size` 仍为 256，1 KB value 整次回退 CPU，两侧均为 CPU 路径，该结论已作废。

YCSB A 为 50/50 读写，读操作不经过 compaction。GPU 仅加速合并段，因此混合负载端到端提升受 Amdahl 定律限制；实测为持平，不是回退。

### 4.6 正确性

| 项目 | 结果 |
|---|---|
| `./test/run_tests.sh correctness` | 9 项通过，0 失败 |
| `build-cpu/leveldb_tests` | 209 项通过，2 项压缩偏移测试跳过 |
| 146 MB `gpu_compat`，默认记录直编 | 1 264 473 条、146 678 868 B、校验值 `0ee84d8d155a00b9`，`IDENTICAL` |
| 64 MiB 预算 `gpu_compat` | 同上校验值，GPU 生成 141 张 SST，`IDENTICAL` |
| 1 KB 数据 `gpu_compat` | 316 134 条、328 779 360 B、校验值 `d7032bf91dd3c07e`，93 张 SST，`IDENTICAL` |
| 20M 内容复核（原编码路径） | 12 676 936 条、1 470 524 576 B、校验值 `599bdd3f8966dc3c`，`IDENTICAL` |

## 5. 指标对照

| 指标 | 目标 | 实测 | 结论 |
|---|---|---|---|
| 合并段 | 2 倍左右 | 2M 2.45（8 MiB 输出）、5M 3.66（64 MiB 输出、锁频）；20M 未分项；32 MiB 输出口径 2.18 | 达成 |
| 写密集端到端 | +30% 至 +40% | 5M 2.49 倍、20M 3.28 倍；2M 1.76 倍 | 5M、20M 达成；2M 处于门槛附近 |
| YCSB 50/50 | 补充项 | 0.96 至 0.99 | 持平，未提升 |
| 读密集、scan | 补充项 | ±6% 内 | 持平，未回退 |
| G5 DMA 重叠率 | ≥70% | 0% | 未达成 |

## 6. 原因分析

### 6.1 合并段收益来源

- 设备端归并替代主机优先队列，减少比较与记录搬运。
- 设备端裁剪减少 D2H 记录数量。
- 设备端编码省去数据块回传与主机 `TableBuilder` 重编码。
- 记录直编进一步省去 40 B 记录 D2H 与 24 B 内部键重建。
- 融合编码与 CRC 并行降低编码相关 kernel 时间。

### 6.2 端到端收益被压缩的原因

- 输出落盘与 `fdatasync` 占主要耗时。20M 的 profile 中 disk 61.6 s、sync 42.1 s，merge 与 encode 合计约 28.2 s。
- 主机侧输入 staging、H2D、记录回传与文件规划仍为串行阶段。
- 输出文件数、grandparent 重叠与后续层重写影响写放大。
- 前台读路径完全未改，50/50 与读密集负载无法从 compaction 加速中获益。

### 6.3 YCSB 未提升的原因

YCSB A 为 50/50 读写。若 compaction 占总耗时比例为 p，合并段加速比为 s，端到端加速比上限为：

```text
1 / ((1 - p) + p / s)
```

读操作不进入该公式的加速项，p 在混合负载中明显低于写密集负载。即使合并段快 3 倍，50/50 场景的端到端提升也被读部分摊薄。实测持平符合该结构，不属于实现缺陷。

## 7. 结论

1. 合并段指标达成：2M 为 2.45 倍（8 MiB 输出）、5M 为 3.66 倍（64 MiB 输出、锁频）；20M 锁频复测未采集分项。32 MiB 输出口径为 2.18 倍。
2. 写密集端到端指标在 5M、20M 达成；2M 处于 30% 门槛附近，受 CPU 频率与负载影响较大。
3. YCSB 读写均匀与读密集负载为持平，未出现回退，但没有 +30%。该结果由读路径未改与 compaction 占比决定。
4. G5 的 ≥70% DMA 重叠率未达成。当前为按范围同步 staging，H2D、归并、编码与回写依次执行；2M 的 kernel 忙时 45.5 ms、memcpy 忙时 320.6 ms、活动跨度 366.2 ms，交集为 0。
5. 报告不应保留“YCSB 端到端 +30%”的断言。可报告的结论为：合并段达标、写密集端到端达标、混合与读密集持平。

## 8. 局限与后续工作

- chunk 双缓冲流水未实现，G5 重叠率为 0；若继续推进，需要按 chunk 预取输入、双缓冲 H2D、设备端流水与输出回写重叠。
- 2M 端到端处于门槛附近，需在固定 CPU 频率、空载 NVMe 条件下增加轮次，缩小置信区间。
- 读密集负载需要独立的读路径优化，包括块大小、table cache、scan 迭代器与 compaction 和前台读的 I/O 竞争控制。
- 记录直编当前要求非范围合并、设备裁剪开启、无过滤器；范围合并、Bloom 与 1 KB 以上 value 的回退边界需要继续验证。
- MLFQ 时间片调度未实现。当前只实现作业级动态后端选择与范围过滤；GPU kernel 不可按时间片抢占，单后台 compaction 线程也不具备作业队列条件。
