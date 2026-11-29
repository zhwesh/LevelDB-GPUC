# 实验记录

> 本文由 AGENTS.md 拆分而来，按时间顺序记录各阶段的实测数据、缺陷与结论。

## 10. G0 门禁实测（2026-11-12）

硬件：RTX 4080 Laptop（58 SM、12 GB、L2 48 MB），PCIe 4.0 x16。
数据：4400 万条 24 B 记录（1.0 GiB），run 内 user key 唯一、跨 run 有重版本；CPU 基线 = `std::priority_queue` 的 k 路归并（MergingIterator 的等价物，**不含** decode/encode，因此对 CPU 有利）。
代码：`test/src/merge_bench.cu`（`ninja -C build-gpu merge_bench`）。

**表 1：合并段耗时（1 GiB，ms）**

| run 数 k | CPU 单线程 | rank | partition | rank 加速 | partition 加速 |
|---|---|---|---|---|---|
| 4 | 1085 | 25.3 | 14.5（拷贝 5.6 + 合并 8.9） | 43× | 75× |
| 8 | 1408 | 39.0 | 23.7（5.4 + 18.3） | 36× | 59× |
| 16 | 1694 | 74.6 | 38.2（5.3 + 32.9） | 23× | 44× |

H2D 传输 1 GiB = 98 ms（10.8 GB/s，pinned bounce）。

1. G0 门禁（partition ≥ 1.5×）以 **40 倍以上**通过；partition 稳定为 rank 的 1.6–2.0×，k 越大优势越大（rank 的 O(k·log m) 随机探测在 k=16 时掉到 590 Mrec/s）。
2. 合并已经不是瓶颈：1 GiB 输入 24 ms，等效 **44 GB/s**，远高于 SSD 读带宽 ⇒ **2× 不可能只靠合并拿到**。

**表 2：真实 compaction 时间分解**（`db_bench --benchmarks=fillrandom,compact`，2M×100 B，`LEVELDB_PROFILE_COMPACTION=1`；99 次 compaction 合计 3128 ms，读 1079 MB / 写 993 MB，345 MB/s）

| 阶段 | 占比 | 内容 |
|---|---|---|
| encode（`TableBuilder::Add`） | 43.1% | 块前缀压缩、restart、CRC、块切分 |
| finish | 22.1% | `Finish()` + fsync + `Close()` + 重开校验 |
| read+merge | 34.5% | `MergingIterator::Next` + 块解码 + `ShouldStopBefore` + filter |
| open | 0.3% | 建输出文件 |

**由此修正计划：**
- 只换合并：上限 1/(1−0.345) ≈ **1.53×**，达不到 +100%。
- 解码 + 合并 + 编码全部上 GPU：理论上限 1/(1−0.776) ≈ **4.5×**，fsync 是硬底（每个输出文件一次，且 `FinishCompactionOutputFile` 还会重开校验）。
- ⇒ P1 范围从"设备端合并"扩为"**设备端解码 + 合并**"；P4（编码）提前到 P2 之后并行推进；fsync 计入预算，必要时用异步写回掩盖（GPComp 的 write-back cache 就是干这个的）。
- 新增门禁：**G2′** 端到端 compaction ≥1.5×（解码 + 合并上 GPU）；**G4′** ≥2.0×（含编码）。

**GDS 租机建议**：不租。GDS 在本课题里只是一个后端（编译开关 + 运行时探测已就绪），本机零拷贝 21.6 GB/s 已远超 SSD 上限；租机要同时满足裸金属/可加载内核模块/真 PCIe NVMe/Quadro 或数据中心卡，调试成本 1–2 天且不保证成功。若确实需要一个 GDS 数字，按 4–8 小时租一台 A6000 裸金属专门验证（预算量级几百元），前置条件见 `docs/design.md` §9 剩余项 1。

## 11. P1 实测：GPU 合并在真实 SST 上逐字节复现 LevelDB 输出

`test/src/gpu_compact.cu` 流程：读 k 个真实 `.ldb` → GPU 解码成 40 B `DRec`（值只存 `raw_all` 偏移）→ 采样 pivot → 切片散射 + 桶内 rank → 回写。CPU 参照路径用 `Table::Open` + `NewMergingIterator(InternalKeyComparator)` + 同一个 `TableBuilder` 写盘，最后 `memcmp`。

**正确性**：k=2/4/6/8/12 全部 `IDENTICAL`（同字节数、同 FNV）。期间修正四个缺陷：① `__builtin_bswap64` 在 device 端不可用（nvcc `#20011-D` 警告，内核静默失败、driver 不报错）；② 首个 bucket 从 `lbs[.][0]` 起切会丢失小于 `piv[0]` 的记录；③ `CopySlices` 的 `dst` 用 run-major 下标读取 bucket-major 的 `slice_off`；④ 两个输入 run 存在**完全相同的 internal key** 时 rank 并列（同一槽写两次、另一槽漏写），按 `file_id` 决定次序，与 `MergingIterator` 的 tie-break 一致。

**性能**（`.agent/bigdb`，8.4 MB/文件，116 B/记录，RTX 4080 Laptop）：

| k | 记录数 | H2D | 解码 | 切片 | rank | GPU 合并合计 | CPU MergingIterator |
|---|---|---|---|---|---|---|---|
| 4 | 446 425 | 5.3 | 0.27 | 0.69 | 0.10 | **6.4 ms** | 70.8 ms（11×） |
| 8 | 740 617 | 8.9 | 0.42 | 0.98 | 0.20 | **10.5 ms** | 131.2 ms（12.5×） |
| 12 | 1 034 953 | 11.6 | 0.66 | 0.99 | 0.29 | **13.5 ms** | 205.6 ms（15×） |

1. 合并段已达 **11–15×**，G1 门禁（逐字节一致）通过；合并本身只剩 10 ms 量级，H2D 占 80%。
2. 但整条 compaction 里合并只占 34.5%，`encode` 43.1% 仍在 CPU（当前回写走 `TableBuilder`，134–329 ms）⇒ 端到端提升仍受限于编码，下一步必须把块编码搬上 GPU（P4 提前）。
3. 显存/内存：k=8 时进程 RSS 924 MB（`raw_all` + `DRec` + 两份字符串流），out-of-core 与零拷贝仍待接入。

## 12. P4 实测：设备端块编码逐字节复现 `TableBuilder`（2026-11-13）

`cuda/sst_encode.{h,cu}`：主机按 `BlockBuilder` 规则**只做计划**（每条记录编码长度、`restart = k % restart_interval == 0`、`buffer + 4*nrestarts + 4 >= block_size` 封块、每个块的 `entry_off/block_off`），设备端一趟写完所有 entry（`varint(shared)/varint(24-shared)/varint(vlen)` + key 后缀 + value）、restart 数组和 `crc32c` 掩码 trailer；index/metaindex/footer 用 LevelDB 自己的 `BlockBuilder`/`Footer` 在主机生成，保证编码不漂移。

**正确性**：`gpu_compact --gpu_encode`（64.6 MiB、588 312 条、k=8、16 237 个 data block）与 CPU `TableBuilder` 输出**同为 67 665 045 字节、FNV 相同 ⇒ `IDENTICAL`**。

| 段 | 耗时 |
|---|---|
| 主机计划（588 k 条） | 8.8 ms |
| 设备 entry 编码 | 0.23 ms |
| 设备 restart + CRC | 0.01 ms |
| 主机 index/metaindex 构建（16 237 块） | 2.0 ms |
| `cudaMalloc` + 上传（≈ 76 MB） | 9.8 ms |
| 67 MB 回传 + 主机缓冲 | 29.0 ms |
| `cudaFree` | 3.8 ms |

**结论**：
1. **编码本身已不在设备端花时间**（0.24 ms / 67 MB ≈ 280 GB/s），原来的 43.1% 编码开销被彻底移走；剩余 45 ms 全是 PCIe 回传与主机内存操作，属 P5 要解决的"落盘流水"。
2. 期间发现两处**必须与 `TableBuilder` 完全一致**的细节，否则字节不同：① index block 用 `block_restart_interval = 1`（`TableBuilder::Rep` 专用 options）；② 建表用 `InternalKeyComparator`（`options.comparator`），否则 `FindShortestSeparator` 会按字节序把 24 B 的 index key 缩成 16 B，整块大小全变。
3. **口径提醒**：`gpu_compact` 的 "CPU 参照"包含每记录一次 `std::string` 构造，比真实 `DBImpl` compaction 慢；加速比一律以 `db_bench` 实测或集成后数据为准，不用该工具的数字对外。

## 13. P1 集成实测：GPU 后端接入 `DBImpl`（2026-11-13）

**接口**：`table/table_builder.h` 的 `AddPreencodedBlock()` 与 `Options::compaction_backend`、`Options::gpu_compaction_min_bytes`；`db/db_impl.cc` 新增 `RunGpuCompaction()`，在 `DoCompactionWork()` 的 CPU 主循环之前分流。返回 `Status::NotSupported` 时记录日志并回退 CPU 路径，不产生半成品文件。

**流程**：按 `MergingIterator` 的子迭代器顺序收集输入文件（L0 在前、L+1 在后）→ `gpu_merge::Merge()` 得到升序记录与值缓冲 → 主机侧按 `DoCompactionWork` 的规则裁剪版本与墓碑（`smallest_snapshot`、`IsBaseLevelForKey`）→ 按 `ShouldStopBefore()` 与 `MaxOutputFileSize()` 切分输出 → 每个输出文件调用 `gpuenc::GpuEncodeTable()` → `WritableFile::Append` + `Sync` + `Close` → 记录 `Output` 元数据，由原有 `InstallCompactionResults()` 提交。

**正确性**：`gpu_compat` 对同一数据库的两份副本分别以 CPU、GPU 后端执行 `CompactRange`，逐键值比较。1 264 473 条记录、146 678 868 字节，内容校验值 `0ee84d8d155a00b9` 相同，GPU 后端生成 140 张 SST；`leveldb_tests` 在启用 CUDA 的构建下同样 209 项通过。

**性能（2 000 000 条、100 B 值、8 MiB 文件，`db_bench --benchmarks=compact`，两个后端交替各跑 4 次）**：

| 轮次 | CPU 后端（ms） | GPU 后端（ms） |
|---|---|---|
| 1 | 1 053 | 984 |
| 2 | 1 003 | 1 018 |
| 3 | 1 017 | 1 009 |
| 4 | 1 019 | 1 002 |
| 中位数 | 1 018 | 1 005 |

比值为 1.01，处于测量噪声范围内。本轮针对集成做了三项优化，GPU 后端由 1 669 ms 降至约 1 005 ms：

| 优化 | 内容 | 效果 |
|---|---|---|
| 值常驻显存 | `gpu_merge::Merge()` 返回 `DeviceValues`，编码器新增 `GpuEncodeTableDevice()` 直接读取显存中的值，省去每次 compaction 约两倍输入量的显存与主机往返 | 大 compaction 的合并段由 235 ms 降至 156 ms |
| 输入缓冲复用与单缓冲读入 | 输入文件直接读入跨调用复用的主机缓冲，取消按 run 的临时缓冲与二次拷贝 | 100 MB 输入读取由 62 ms 降至 15 ms |
| 主机侧去分配 | 输出切分与内部键构造改用 24 字节栈缓冲，取消每条记录一次 `std::string` 分配 | 合计段减少约 150 ms |

**分段对比**（`LEVELDB_PROFILE_COMPACTION=1`，单次运行，两个后端的 compaction 集合不同，仅作量级参考）：

| 段 | CPU 后端 | GPU 后端 |
|---|---|---|
| 读文件与归并 | 350 ms（read+merge） | 392 ms（含读文件、主机到显存、核函数、记录回传） |
| 版本裁剪 | 含在上一行 | 95 ms |
| 编码 | 580 ms | 186 ms |
| 收尾/写盘 | 117 ms（finish） | 248 ms（write） |

编码段节省约 394 ms，是当前唯一的净收益来源；该收益被版本裁剪（95 ms）、记录回传与主机侧修正（约 18 ms）、按文件回传与写盘（较 CPU 多约 130 ms）以及读文件路径抵消，净结果接近持平。

**测量波动**：4 轮中出现 1 次耗时约 2.5 倍的离群值（2 526 ms），对应合并段整体放慢约 4 倍，尚未定位。该现象使单次对比不可靠，报告与门禁判断一律采用多轮交替测量。

**结论与后续**：设备端合并与编码已不是瓶颈，当前开销由「读文件 → 显存 → 核函数 → 主机 → 写盘」的串行链路与每文件一次 `Sync()` 构成。要达到 G3（1.2–1.5×），需完成两项结构性改动：一是按输出文件流水，编码第 i+1 个文件的同时回传并写入第 i 个文件；二是版本裁剪迁移到设备侧（P2），取消记录回传与主机侧逐条修正。此外需定位上述离群值的成因。

**新增测试入口**：`./test/run_tests.sh correctness` 现含 8 项，其中"CPU与GPU后端合并结果一致"校验 `gpu_compat` 的内容校验值与设备端产出表数量。

## 14. 内核优化实测（2026-11-13）

改动集中在 `cuda/gpu_merge.cu`，接口与输出格式不变，`gpu_compact` 与 `gpu_compat` 均保持逐字节一致。

**改动清单**

| 改动 | 内容 | 理由 |
|---|---|---|
| 切片散射改为块级 | 原实现为每线程一个切片、线程内串行拷贝 40 B 记录，warp 内 32 个地址流无合并；改为每块一个切片、块内跨步拷贝 | 该段有效带宽由 88 GB/s 升至 135 GB/s（约 1.5 倍），切片耗时由 1.10 ms 降至 0.62 ms |
| 块计数与前缀和留在设备 | 新增 `ScanCounts`（1024 线程、共享内存 Hillis-Steele 扫描）与 `Bookkeep`（桶内切片表与桶偏移），取代两次 `cudaMemcpy` 往返与主机前缀和 | 每次合并减少 2 次同步、3 次主机到设备拷贝 |
| pivot 选择移入设备 | `PickPivots` 单块内选出最长 run 并采样，删除主机侧的 run 长度判断 | 删除一次主机到设备往返，`npivots` 固定为 1024 |
| 输入暂存改为固定内存 | `cudaHostAlloc` 分配并跨调用复用，失败时退回可分页内存 | 主机到显存拷贝由 8.9 GB/s 升至约 10.1 GB/s |
| 记录回传删除逐条转换 | `DRec` 与 `MergedRecord` 字段顺序一致，直接整块回传；越界校验改为就地扫描 | 删除每条记录一次结构体构造，2M 条规模节省约 0.1 s |

**内核耗时**（`test/data/db`，8 个输入文件、1 045 083 条、114.9 MiB）

| 段 | 优化前 | 优化后 |
|---|---|---|
| 切片散射 | 1.10 ms（按 588 312 条折算） | 0.62 ms |
| 记录解码 | 0.75 ms（折算） | 0.64 ms |
| 桶内归并 | 0.36 ms（折算） | 0.29 ms |
| 计数与前缀和 | 0.43 ms | 0.39 ms |

三个内核的合计耗时已降至约 1.9 ms，输入 114.9 MiB，等效输入带宽约 60 GB/s；其中解码已达 245 GB/s，接近该段访存上限。

**端到端**（2 000 000 条、100 B 值、8 MiB 文件，`db_bench --benchmarks=compact`，两个后端交替各 3 次）

| 后端 | 第 1 次 | 第 2 次 | 第 3 次 | 均值 |
|---|---|---|---|---|
| CPU | 1 026.6 ms | 1 017.5 ms | 1 011.0 ms | 1 018.4 ms |
| GPU | 807.6 ms | 830.3 ms | 811.2 ms | 816.4 ms |

比值为 1.25。相对本轮之前（GPU 1 005 ms）降低 189 ms，主要来自切片散射、主机侧逐条转换与两次同步的消除。

**内核融合与 CUDA Graph 评估**

实测单次内核启动开销为 1.81 µs（`launch_probe`，2000 次空内核平均）。当前每次合并启动 7 个内核，合计约 12.7 µs，占 80 ms 合并段的 0.016%，占端到端 816 ms 的 0.0016%。CUDA Graph 可将该部分压到约 9 µs，融合内核可将 7 次启动压到 3 次。两者收益均低于测量噪声，暂不实施；待合并段其余部分（读文件约 45 ms、记录回传约 4 ms、逐文件写盘）压缩后再评估。

**正确性**：`./test/run_tests.sh correctness` 8 项全部通过；`gpu_compact` 在 `test/data/db` 上输出与 CPU 路径逐字节一致（119 785 452 字节）。

## 15. P2 设备端版本裁剪（2026-11-13）

**目的**：版本裁剪原先在主机侧逐条比较并构造键，16 次 compaction 合计 214 ms；回传的记录中还包含随后被丢弃的版本。将裁剪移到设备端后，主机只接收可见版本。

**规则**（与 `DBImpl::DoCompactionWork` 等价）：记录按 user key 升序、同组内按 seq 降序排列。若同一 user key 的前一条记录序列号大于 `smallest_snapshot`，则当前记录保留；首个序列号不大于 `smallest_snapshot` 的记录为最老可见版本，若其类型为删除且 `IsBaseLevelForKey` 为真则丢弃；该记录之后的版本全部丢弃。

**实现**（`cuda/gpu_merge.cu`）：

| 内核 | 作用 |
|---|---|
| `MarkKeep` | 每条记录与前一记录比较用户键与序列号，写入保留标志；首个不可见的删除记录经 `atomicAdd` 追加为墓碑候选 |
| `CollectCandKeys` | 按 20 字节步长输出候选键（16 字节用户键 + 4 字节长度） |
| `ApplyCand` | 主机回传判定后清除对应候选的保留标志 |
| `ScanKeepLocal` / `ScanBlockSums` / `AddBlockOffsets` | 1024 线程块内 Hillis-Steele 扫描、块和扫描与偏移相加，得到保留标志的全局前缀和 |
| `ScatterKept` | 将保留记录稠密化到输出缓冲 |

主机侧 `TrimOnDevice()` 依次调度上述内核，并在候选非空时按升序调用 `Compaction::IsBaseLevelForKey()`。新增接口 `gpu_merge::TrimOptions`（`enabled`、`smallest_snapshot`、`is_base_level`、`ctx`）与 `Options::gpu_device_trim`（默认 true），`db_bench` 增加 `--gpu_device_trim=0/1` 用于消融。

**正确性**：`./test/run_tests.sh correctness` 8 项全部通过；`gpu_compat` 在 1 264 473 条记录上 CPU 与 GPU 后端内容校验值相同，GPU 生成 140 张 SST。

**性能**（2 000 000 条、100 B 值、8 MiB 文件，`db_bench --benchmarks=fillrandom,compact`，三种配置交替 5 轮，取 `compact` 段）

| 轮次 | CPU（ms） | GPU 设备裁剪（ms） | GPU 主机裁剪（ms） |
|---|---|---|---|
| 1 | 1 279 | 991 | 1 091 |
| 2 | 1 007 | 689 | 773 |
| 3 | 1 022 | 673 | 761 |
| 4 | 1 126 | 685 | 763 |
| 5 | 1 037 | 673 | 766 |
| 中位数 | 1 037 | 685 | 766 |

设备裁剪相对 CPU 后端为 1.51 倍，相对主机裁剪为 1.12 倍。第 1 轮为冷启动，三种配置同时偏高。

**分段对比**（`LEVELDB_PROFILE_COMPACTION=1`，16 次 GPU compaction 合计）

| 段 | 设备裁剪 | 主机裁剪 |
|---|---|---|
| 合并（含读文件与传输） | 426 ms | 422 ms |
| 版本裁剪 | 9 ms | 214 ms |
| 设备端编码 | 290 ms | 293 ms |
| 回传与写盘 | 423 ms | 447 ms |
| 合计 | 1 320 ms | 1 544 ms |

设备裁剪本身在设备上不足 1 ms，剩余 9 ms 为候选处理与同步。

**结论与下一步**：写盘（423 ms）与合并段（426 ms，含读文件）成为主要开销，编码 290 ms 次之。下一步按输出文件流水（编码第 i+1 个文件的同时回传并写入第 i 个文件），并评估以零拷贝方式读取输入文件。

## 16. 输出文件异步写入（2026-11-13）

**动机**：写盘段在 16 次 GPU compaction 中合计 423 ms，与编码段 290 ms 串行。单个输出文件的 `Append` 与 `Sync` 期间，设备侧处于空闲。

**实现**（`db/db_impl.cc`）：新增 `GpuFileWriter`，内部维护任务队列、互斥量与条件变量，由一条工作线程执行 `NewWritableFile`、`Append`、`Sync`、`Close`。队列深度为 2，主线程提交第 i 个文件后立即编码第 i+1 个文件。文件号仍在主线程的 `mutex_` 内分配并登记 `pending_outputs_`，`InstallCompactionResults` 与崩溃语义不变。`Finish()` 等待全部文件落盘并返回首个错误。新增 `Options::gpu_async_write`（默认 true），`db_bench` 增加 `--gpu_async_write=0/1`；该值为 0 时在同一线程内写盘，用于消融。

**正确性**：`./test/run_tests.sh correctness` 8 项全部通过。

**性能**（2 000 000 条、100 B 值、8 MiB 文件，`db_bench --benchmarks=fillrandom,compact`，交替运行，取 `compact` 段）

| 配置 | 样本数 | 中位数 | 范围 |
|---|---|---|---|
| CPU 后端 | 7 | 989 ms | 960 至 1 053 ms |
| GPU 后端，同步写盘 | 7 | 691 ms | 668 至 696 ms |
| GPU 后端，异步写盘 | 7 | 576 ms | 555 至 593 ms |

异步写盘相对同步写盘为 1.20 倍，相对 CPU 后端为 1.72 倍；同步写盘相对 CPU 后端为 1.43 倍。分段统计中写盘段由 423 ms 降至 1 至 2 ms，全部与编码重叠。

**测量条件**：接入电源且电池充电完成后测量，取第 4 轮至第 10 轮，共 7 轮。前 3 轮处于插电初期，CPU 功耗上限尚未恢复，三种配置的耗时分别高出 15% 至 25%（CPU 1 174 至 1 232 ms、同步 908 至 978 ms、异步 786 至 881 ms），已剔除。GPU 侧 SM 时钟全程为 1 500 MHz（上限 3 105 MHz），功耗 25 至 27 W；执行 `nvidia-smi -lgc` 需 root 权限，当前账户无法锁频，因此时钟未显式锁定，三种配置在同一功耗状态下交替测量。稳定段内样本极差小于 10%，单次离群样本不再出现。

**结论与下一步**：写盘已移出关键路径，合并段（含读文件与主机到显存传输）成为唯一大项。下一步将读文件、合并、编码、写盘四段按 chunk 流水化。


## 17. 关键路径压缩：主机侧循环与传输暂存（2026-11-13）

**动机**：第 16 节的异步写盘把写盘移出关键路径后，单次 compaction 的耗时分布为读文件 3.0 ms、主机到显存 2.0 ms、解码与归并 0.5 ms、记录回传 0.7 ms、编码 9 至 13 ms、写盘 2 µs，另有约 12 ms 落在主机侧的切分循环与内部键构造，合计 28 至 35 ms。本节处理该 12 ms。

**改动**

| 位置 | 内容 |
|---|---|
| `db/db_impl.cc` `RunGpuCompaction` | 内部键、`val_off`、`val_len` 三个数组每次 compaction 只构建一遍；`flush_chunk` 按下标切片，不再为每个输出文件重建 |
| `cuda/sst_encode.{h,cu}` | 新增 `GpuEncodeTableDevicePtr()`，接受调用方持有的键与偏移指针，省去每个文件的缓冲区复制与二次上传 |
| `db/version_set.h` | 新增 `Compaction::grandparents()`，暴露祖父文件列表 |
| `db/db_impl.cc` 切分循环 | `ShouldStopBefore()` 仅在键越过下一个祖父文件最大键时调用，其余记录仅比较 24 字节键 |
| `cuda/sst_encode.cu` | 显存到主机拷贝先落到 `cudaHostAlloc` 的固定内存，再复制给调用方；本机可页换出目标的实测带宽为 1.8 GB/s，固定内存为 10 GB/s |
| `db/db_impl.cc` `GpuFileWriter` | 队列深度由 2 提高到 4 |
| `db/db_impl.cc` 统计 | 分段输出增加 `split`、`build`、`flush`、`finish` 与编码器内部的 `plan`、`index`、`alloc`、`enc`、`d2h` |

**分段对比**（2 000 000 条、100 B 值、8 MiB 文件，单次 compaction，µs）

| 分段 | 改动前 | 改动后 |
|---|---|---|
| 切分循环（含编码） | 7 978 至 17 465 | 246 至 400（编码单列） |
| 内部键构建 | 1 442 至 3 017 | 1 388 至 2 516 |
| 编码 | 6 297 至 13 412 | 7 049 至 10 497 |
| 写盘队列排空 | 未单列 | 4 925 至 9 654 |
| 合计 | 22 187 至 35 095 | 22 057 至 29 876 |

切分循环由约 8 至 17 ms 降至 0.2 至 0.4 ms，内部键构建由每文件一次改为每 compaction 一次。合计耗时变化在测量噪声范围内，未出现数量级改善。

**端到端**：`./test/run_tests.sh correctness` 8 项全部通过。交替测量得到 CPU 后端 1 050 至 1 354 ms、GPU 后端 613 至 916 ms，比值 1.48 至 1.71；同一配置的绝对耗时在连续测量中漂移约 30%，与本机 CPU 长时间满载后的降频一致，因此对外只报告比值区间。

**剩余大项**（单次 compaction）：读输入文件 1.7 至 4.2 ms、主机到显存 1.2 至 2.0 ms、编码 7 至 10.5 ms（其中主机块规划 1.3 至 3.3 ms、显存分配与上传 0.5 至 2.0 ms、设备内核约 2.5 ms、回传约 1 ms）、写盘队列排空 4.9 至 9.7 ms。

**下一步**：块规划下沉设备端（1.3 至 3.3 ms）、编码内核访存改造（约 2.5 ms）、显存到主机拷贝与下一个文件的编码重叠（约 1 ms）。

## 18. 输入文件就地映射：负结果与回退（2026-11-13）

**动机**：单次 compaction 中读输入文件 1.7 至 4.2 ms、主机到显存 1.2 至 2.0 ms，两项合计约占 22 至 30 ms 的五分之一。目标是取消暂存复制与主机到显存传输。

**实现**：`cuda/gpu_merge.cu` 新增 `MapInputs()`，将各输入文件按页对齐映射到一段连续虚拟地址（先 `PROT_NONE` 预留，再逐文件 `MAP_FIXED`），对整段调用 `cudaHostRegister(..., cudaHostRegisterMapped)` 并取设备别名；`LoadRun()` 拆分为 `StageRun()`（复制）与 `LoadRun()`（只解析），映射成功时跳过复制。默认路径不变，映射由环境变量 `LEVELDB_GPU_MAP` 打开。

**测量**（2 000 000 条、100 B 值、8 MiB 文件，GPU 后端，交替 3 轮）

| 配置 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---|---|---|---|
| 就地映射 | 684.7 ms | 680.3 ms | 697.1 ms |
| 暂存复制（原路径） | 642.9 ms | 603.6 ms | 597.6 ms |

同一时段 CPU 后端为 1 046.98、1 055.34、1 040.65 ms，对应暂存路径的比值为 1.68 至 1.75。

**分析**：映射路径将读文件段由 1.7 至 4.2 ms 降至 0.1 至 0.2 ms，但编码段的显存到主机等待由约 1 ms 升至 7 至 14 ms。原因是值字节此时仍驻留主机页缓存，编码内核按排序后的分散偏移逐条读取，单次读取约 100 B，PCIe 上的分散小读无法达到批量传输的带宽。将整段输入再复制到显存可消除该问题，但复制量与原先的主机到显存传输相同，只省下暂存复制，收益不足以抵消注册与页锁定的开销。

**结论**：默认保留暂存复制路径。零拷贝读取适合顺序、大批量的访问模式（`dma_bench` 实测 21.6 GB/s），与本模块"按排序结果分散取值"的访问模式不匹配。映射实现保留在 `LEVELDB_GPU_MAP` 开关之后，供后续分块流水复用。正确性 8 项全部通过。

## 19. 设备到主机回传路径简化与测量口径（2026-11-13）

**改动**：`cuda/sst_encode.cu` 取消经固定内存中转的回传。原实现先 `cudaMemcpy` 到 `cudaHostAlloc` 缓冲，再整文件复制进调用方的 `std::vector`；现改为先按文件总长 `resize` 调用方缓冲，再由 `cudaMemcpy` 直接写入。固定内存辅助函数一并删除。

**测量**（7 245 309 字节的输出文件，`GPUENC_DEBUG=1`）

| 路径 | 设备到主机回传 | 带宽 |
|---|---|---|
| 固定内存中转（原） | 2.02 ms | 3.6 GB/s |
| 直接写入调用方缓冲 | 1.54 至 2.20 ms | 3.3 至 4.7 GB/s |

两条路径处于测量噪声范围内。改动保留的原因是少一次整文件复制与一个常驻固定缓冲。回传带宽低于 `dma_bench` 的 10 GB/s，原因是目的缓冲为可分页内存，驱动需经自有暂存区中转。

**端到端**（2 000 000 条、100 B 值、8 MiB 文件，交替 3 轮）

| 轮次 | CPU 后端 | GPU 后端 | 比值 |
|---|---|---|---|
| 1 | 1 343.9 ms | 936.5 ms | 1.43 |
| 2 | 1 069.7 ms | 602.2 ms | 1.78 |
| 3 | 1 110.3 ms | 607.8 ms | 1.83 |

第 1 轮三种配置同时偏高，对应插电后 CPU 功耗上限尚未恢复，与 §16 的现象一致。

**口径说明**：`DBImpl::FinishCompactionOutputFile` 在 `Sync`、`Close` 之后会以 `TableCache::NewIterator` 重新打开输出表做可用性校验，CPU 路径包含该步骤；GPU 路径当前省略该校验。该差异使 GPU 路径每输出文件少一次打开与索引读取，报告对比时应予说明，或在后续版本中补齐。

**正确性**：`./test/run_tests.sh correctness` 8 项全部通过（`gpu_compat` 140 张 SST、`leveldb_tests` 209 项）。

## 20. 分阶段实测与瓶颈归属（2026-11-13）

**改动**

| 位置 | 内容 | 效果 |
|---|---|---|
| `db/db_impl.cc` `GpuFileWriter` | 缓冲区改为由写线程回收：`Acquire()` 取回已写完的缓冲，写线程在 `Write` 后将缓冲放回空闲表 | 避免每个输出文件重新触发缺页 |
| `cuda/sst_encode.cu` `EncodeEntriesKernel` | 改为每 warp 处理一条记录，32 个 lane 分担值字节的复制；条目头与键由 lane 0 写入 | 单文件内核耗时 1.57 ms 降至 1.13 ms（63 550 条、1 766 块） |

**聚合剖析**（2 000 000 条、100 B 值、8 MiB 文件，`LEVELDB_PROFILE_COMPACTION=1`）

| 后端 | 作业数 | 合计 | 读文件与归并 | 编码 | 收尾 | 其他 |
|---|---|---|---|---|---|---|
| CPU | 553 | 2 037 ms | 650 ms（31.9%） | 1 150 ms（56.5%） | 235 ms（11.5%） | 打开 2 ms |
| GPU | 16 | 1 093 ms | 412 ms（37.7%） | 362 ms（33.1%） | 189 ms（17.3%） | 裁剪 9、切分 18、内部键 101 ms |

同一批次比值为 1.86。GPU 侧单次作业（3 个输入、约 20 MB）的分段：读文件与归并 4.7 ms、内部键 2.2 ms、编码 6.5 ms（其中主机规划 1.2、设备内核约 2.3、回传 3.0）、裁剪与切分 0.4 ms、写盘排空 7.3 ms。

**归属结论**

1. 设备计算不是瓶颈：单次合并的内核合计约 1.9 ms，占作业耗时不足 10%；分区归并相对 CPU 优先队列为 44 至 75 倍。
2. 磁盘不是瓶颈：输入来自页缓存，输出经页缓存回写；每输出文件一次 `Sync` 是两条路径共有的固定成本。
3. 瓶颈在数据搬运：每个输入字节依次经过页缓存、暂存缓冲、显存、编码缓冲、主机缓冲、页缓存，共五段串行搬运，累计搬移量约为有效数据的两倍，各段带宽 3 至 10 GB/s，合计 20 至 25 ms，与单次作业实测的 22 至 30 ms 相符。
4. 依 Amdahl 估算，CPU 路径中 650 ms 的归并与 1 150 ms 的编码被移走后，理论上限为 2 037 / 235 ≈ 8.7 倍；实测 1.86 倍，差额来自替代阶段自身的搬运开销（归并段 412 ms、编码回传 362 ms）。

**下一步**：将回传改为固定内存直写（取消向量中转，回传带宽由约 3 GB/s 提升到约 10 GB/s），并将读文件、编码、回传、写盘按 chunk 流水化；预计单次作业降至 12 至 15 ms。

## 21. 回传直写与写盘耗时归属（2026-11-13）

**改动**：`cuda/sst_encode.{h,cu}` 新增 `GpuEncodeTableStaged()` 与 `ReleaseStaged()`。编码结果写入模块自持的固定内存槽（8 个），写入线程直接以该缓冲调用 `Append`，落盘后归还原槽；`db/db_impl.cc` 的 `GpuFileWriter` 改为接收（指针、长度、槽号），不再经 `std::vector` 中转。槽位用尽时编码线程阻塞，形成对写线程的背压。

**写盘耗时**（`LEVELDB_PROFILE_COMPACTION=1` 新增 `disk` 字段，为写线程在 `NewWritableFile`、`Append`、`Sync`、`Close` 内的累计时间）

| 作业 | 输出文件 | 作业合计 | 其中写盘 |
|---|---|---|---|
| 3 输入、3 输出 | 3 | 37.3 ms | 19.8 ms |
| 3 输入、2 输出 | 2 | 31.6 ms | 20.1 ms |
| 3 输入、3 输出 | 3 | 43.8 ms | 24.1 ms |

单文件写盘 7 至 8 ms，等效 600 至 700 MB/s（4 至 5 MB 文件，含一次 `Sync`）。该时段系统负载均值 3.5 至 3.9，含浏览器与编辑器。

**端到端**（2 000 000 条、100 B 值、8 MiB 文件，`fillrandom,compact`，交替 3 轮）

| 轮次 | CPU 后端 compact | GPU 后端 compact |
|---|---|---|
| 1 | 831.8 ms | 586.6 ms |
| 2 | 809.9 ms | 551.2 ms |
| 3 | 809.9 ms | 555.4 ms |

GPU 侧稳定在 551 至 587 ms；CPU 侧在本机不同时段为 810 至 1 050 ms（取决于 CPU 频率状态），因此比值在 1.45 至 1.8 之间波动。写入阶段（`fillrandom`）两个后端均为 1.42 至 1.46 µs/op，说明在该写入速率下 compaction 不在用户可见的关键路径上。

**结论**：单次作业的耗时为写盘 20 ms、编码 7 至 8 ms、读文件与归并 6 至 10 ms、内部键 2 至 4 ms。写盘已成为最大单项，其成本由每输出文件一次 `Sync` 与当前磁盘负载决定，而非 GPU。后续若继续压缩，应减少输出文件数（增大 `max_file_size`）或把 `Sync` 与更多文件重叠。

## 22. 大输出文件实验、一处回归缺陷与主机侧优化（2026-11-14）

**实验**：将 `max_file_size` 由 8 MiB 提到 32 MiB，两条路径同时变快，输出文件数降至四分之一，`Sync` 次数同比减少。

| 文件大小 | CPU 后端 compact | GPU 后端 compact | 比值 |
|---|---|---|---|
| 8 MiB | 1 098.0 ms | 573.7 ms | 1.91 |
| 32 MiB | 842.9 ms | 426.3 ms | 1.98 |

该时段机器较慢（`fillrandom` 由 1.44 升至 1.60 至 1.94 µs/op），因此只比较同一时段的相对值。

**回归缺陷**：并行化编码计划的长度计算时，restart 条目的长度写成了 `varint(vl) + 24 + 24 + vl + 1`，正确值为 `varint(vl) + 24 + vl + 2`，每个 restart 条目多算 23 字节。后果是块内条目偏移错误，输出表布局损坏：GPU 路径再次读取自家输出时越界，CPU 回退路径在 `FindShortestSeparator` 处抛出 `std::length_error`。缺陷由 32 MiB 实验暴露，修复后 `gpu_compat` 在 1 264 473 条记录上重新一致（175 张 SST）。

**防御**：`cuda/gpu_merge.cu` 的 `DecodeBlock` 增加校验：前缀长度与键长之和不得超过 24 字节，条目不得越出块尾；违反时置错误标志，`Merge()` 返回失败并整体回退 CPU 路径，避免越界写。

**主机侧优化**

| 位置 | 内容 | 效果 |
|---|---|---|
| `db/db_impl.cc` 内部键构建 | 合并记录已按小端保存用户键两个字与标签，改为三次 8 字节写，删除逐字节复制 | 965 240 条由 16.5 ms 降至 5.2 ms |
| `cuda/sst_encode.cu` 计划 | 前缀长度与条目长度按 8 线程并行计算，计划数组改为线程内复用 | 单次编码计划由 16.2 ms 降至 15.2 ms 量级（受机器负载影响，改善有限） |

**当前状态**：32 MiB 输出文件下 GPU 后端 compact 426 ms、CPU 后端 843 ms；正确性 8 项通过。写盘仍是最大单项，约占单次作业的三分之一到一半，且为两条路径共有。

## 23. YCSB 核心负载与写压力下的实测（2026-11-14）

**新增工具**：`benchmarks/ycsb_bench.cc`，构建产物位于 `test/bin/ycsb_bench`。支持 YCSB core 六个负载（`--workload=a` 至 `f`）、`uniform` 与 `zipfian` 分布、1 至 8 个客户端线程、`--load` 预载、`--read/--update/--insert/--scan` 自定义比例，输出吞吐、平均延迟、p50、p99 与最大延迟。键为 16 字节（前 8 字节为零，后 8 字节按大端存放编号），值长度可配。

**低压力**（2 000 000 键、100 B 值、单线程、500 000 次操作，两个后端各用同一份预载数据）

| 负载 | CPU ops/s | GPU ops/s | p99 CPU | p99 GPU |
|---|---|---|---|---|
| A 50/50 | 623 093 | 627 954 | 5 | 5 |
| B 95/5 | 796 764 | 805 281 | 5 | 4 |
| C 只读 | 845 213 | 879 314 | 4 | 4 |
| D 95 读 5 插入 | 810 432 | 802 188 | 4 | 4 |
| E 95 扫描 | 99 847 | 99 392 | 18 | 19 |
| F 读改写 | 508 170 | 511 672 | 6 | 6 |

两者差异在噪声内。原因是该压力下后台合并有 2 倍以上余量，合并不在用户可见的关键路径上。

**写压力**（500 000 键、1 KB 值、8 线程、800 000 次操作、workload A）

| 后端 | 吞吐 | 平均延迟 | p99 | 最大延迟 |
|---|---|---|---|---|
| CPU | 486 148 ops/s | 15.8 µs | 58 µs | 3 631 µs |
| GPU | 442 548 ops/s | 17.3 µs | 59 µs | 80 333 µs |

GPU 后端略慢，最大延迟高一个数量级。分段剖析（400 000 次操作、8 线程）显示：CPU 后端 3 次合并合计 402.9 ms（单次 134 ms），GPU 后端 6 次合并合计 929.4 ms（单次 155 ms）。即在该负载下单次合并并未变快，且因单次耗时更长，L0 累积更多、触发次数翻倍，写停顿窗口随之变长。

**原因分析**：该负载的合并输入约 33 MB、输出 1 至 2 个文件，而此前测到 2 倍的场景是 40 MB 输入、4 个输出文件。小规模合并中，设备端固定开销（显存 arena 扩容、固定内存槽、额外的记录与结果搬运）占比上升，抵掉了编码段节省的时间。

**下一步**：剖析单输入 33 MB 作业在两个后端的分段，确认设备端固定开销的具体数额；据此提高 `gpu_compaction_min_bytes`，使中等规模合并不进入设备路径。

## 24. 固定内存分配的代价与写停顿（2026-11-14）

**定位**：用 `nsys` 对写压力负载（500 000 键、1 KB 值、8 线程、workload A）做 API 采样，`cudaHostAlloc` 占 CUDA API 总时间的 73% 至 76%，6 至 7 次调用合计 156 至 203 ms，单次最长 93 ms。该开销落在首次合并上，造成约 80 ms 的写停顿，并使 L0 提前累积，后续合并次数由 6 次增至 14 次。

**改动**

| 位置 | 内容 |
|---|---|
| `cuda/gpu_merge.cu` `HostRaw()` | 输入暂存缓冲改为可分页内存并保留 1.5 倍余量。固定内存只加速主机到显存拷贝（约 10 GB/s 对 8.9 GB/s），而锁定一百兆字节要花数十毫秒，不划算 |
| `cuda/sst_encode.cu` `EnsureSlot()` | 输出槽位按 1.5 倍加 1 MiB 预留，减少重复重新分配 |
| `cuda/sst_encode.cu` `WarmupSlots()` + `db/db_impl.cc` `DB::Open` | 后端为 GPU 时在打开阶段预先锁定 8 个 48 MiB 槽位，把锁定成本移出写路径 |

**结果**（同一负载，各 2 轮交替）

| 轮次 | CPU ops/s | GPU ops/s | 最大延迟 CPU | 最大延迟 GPU |
|---|---|---|---|---|
| 1 | 457 475 | 477 775 | 4.1 ms | 4.4 ms |
| 2 | 477 532 | 483 515 | 4.0 ms | 4.0 ms |

最大延迟由 80 ms 降至 4 ms，与 CPU 路径持平；吞吐由落后 9% 转为领先 1% 至 4%。单次合并耗时（`LEVELDB_PROFILE_COMPACTION=1`，同一时段）：CPU 4 次共 670.8 ms（单次 167.7 ms），GPU 10 次共 1 541.5 ms（单次 154.2 ms），GPU 单次快 8%。合并次数仍多于 CPU 路径，因为两条路径的 L0 累积过程不同，该差异属于工作负载形状而非单次效率。

**正确性**：`./test/run_tests.sh correctness` 8 项通过（`gpu_compat` 140 张 SST、`leveldb_tests` 209 项）。

## 25. 值大小分界与回退阈值（2026-11-14）

**现象**：500 000 条、1 KB 值、32 MiB 写缓冲的 `fillrandom`，CPU 后端 3.5 至 3.6 µs/op（276 MB/s），GPU 后端 7.3 至 10.2 µs/op（128 MB/s），写入慢一倍以上。将写缓冲提到 256 MiB 使写入期间不触发合并后，两者均为 2.8 µs/op，说明 slowdown 来自并发合并而非写入路径本身。

**单次合并对比**（同一配置，`fillrandom,compact` 同一进程）：compact 段 CPU 1 124.5 ms、GPU 794.6 ms，GPU 快 1.41 倍。即单次合并的体量上 GPU 仍占优，但在写入并发场景下，合并线程占用内存带宽与主机 CPU，把写线程拖慢；一旦单次合并跟不上 memtable 落盘节奏，L0 堆积，后续合并规模翻倍（同一时段 GPU 侧累计 2 922 MB 输入，CPU 侧 760 MB）。

**改动**：`Options::gpu_compaction_max_value_size`（默认 256 字节）。`RunGpuCompaction()` 在通过体量门槛后，用 `TableCache::NewIterator` 读取第一个输入文件的首条记录取 `value().size()`，超过阈值即返回 `NotSupported` 回退 CPU。该采样只读一个数据块，成本在微秒量级。

**效果**：1 KB 值 `fillrandom` 由 7.3 至 10.2 µs/op 回到 3.42 µs/op（290 MB/s），与 CPU 路径持平；100 B 值路径不受影响，仍走设备（2M 条、32 MiB 文件下 compact 段 708 ms 降至 372 ms，1.90 倍，GPU 生成 36 张表）。

**结论**：设备路径适用于小值、大批量的合并；值较大时合并转为 I/O 密集，设备路径的三次额外搬运（暂存、主机到显存、显存到主机）超过编码段节省的时间，应回退。该分界与 gLSM 报告的 256 字节量级一致。

**正确性**：`./test/run_tests.sh correctness` 8 项通过。

## 26. 评测矩阵与测量协议（2026-11-14）

**工具**：`test/eval_matrix.py`（入口 `./test/run_tests.sh eval`），结果写入 `docs/eval.md`。覆盖 `db_bench` 的 compaction 段与写入吞吐、YCSB 六个核心负载（单线程与 8 线程）、9:1 至 1:9 的读写比扫描，两种值大小（100 B 与 1 KB）。每行结果附带设备端生成的表数量，用于确认设备路径是否真的参与。

**协议**：同一配置的两个后端在同一时间窗内交替执行，共三轮，取成对比值的中位数。原因是本机在连续测量中漂移可达 30% 至 50%（CPU 频率、后台负载、磁盘占用都会变化），先测完 CPU 再测 GPU 会得到系统性偏差。

**结果**

| 场景 | CPU | GPU | 比值 | 设备表数 |
|---|---|---|---|---|
| compaction，2M × 100 B | 712.8 ms | 381.9 ms | 1.87 | 36 |
| 写入，2M × 100 B | 1.542 µs | 1.538 µs | 1.00 | — |
| compaction，500k × 1 KB（默认） | 1 595.2 ms | 1 561.7 ms | 1.02 | 0 |
| compaction，500k × 1 KB（强制设备） | 1 595.2 ms | 810.1 ms | 1.42 | 106 |
| 写入，500k × 1 KB | 3.07 µs | 2.98 µs | 1.03 | — |

YCSB 与读写比扫描的差异均在 ±6% 以内，设备路径只在更新密集的 A、F 负载中触发。

**结论**：小值、大批量合并是设备路径的收益区间（1.87 倍）；值达到 1 KB 时默认回退，两条路径持平；写入路径不受影响。测量协议的调整使同一配置的三次读数由相差一倍收窄到 10% 以内。

## 27. 频率控制与比较公平性（2026-11-14）

**问题**：GPU 侧固定 1 500 MHz 后，CPU 侧若不固定，两者处在不同的功耗状态，读数不可复现。曾尝试把 CPU 也固定到 1 500 MHz 以求"数字对齐"，实测表明该设置严重压低 CPU 基线。

**证据**（2M 条 100 B 值、32 MiB 输出文件、交替三轮）

| CPU 频率 | CPU 后端 compaction | GPU 后端 compaction | 两后端中位之比 |
|---|---|---|---|
| 未锁频（睿频开启） | 712.8 ms | 381.9 ms | 1.87 |
| 固定 1 500 MHz | 1 618.9 ms | 696.0 ms | 2.33 |
| 固定 3.5 GHz | 727.7 ms | 429.4 ms | 1.69 |

CPU 固定到 1 500 MHz 后，CPU 基线翻倍，比值由 1.87 抬到 2.33。该提升来自压制对照方，不是设备性能变化，因此不采用。

**采用的口径**：CPU 固定 3.5 GHz（本机持续满载可稳定的档位），GPU 固定 1 500 MHz，两者均在测试条件中注明各自上限（5.4 GHz 与 3 105 MHz）。另有未锁频的同套测量作为附录（`docs/eval-unlocked.md`），两种设置的结论方向一致。

**理由**：锁频的目的是让读数可复现，不是让两边的数字对称。跨架构的频率数值不具备可比性，把 GPU 频率与 CPU 频率设为同一数值没有物理含义。

## 28. 输入读取与上传重叠（2026-11-14）

**动机**：单次合并开始时，输入文件先整段读入主机缓冲，再由一次 `cudaMemcpy` 整体上传，两段串行。以 40 MB 输入为例，读入约 14 ms、上传约 9 ms，合计 23 ms 在任何编码工作开始之前。

**改动**（`cuda/gpu_merge.cu`）：改用两个固定内存暂存缓冲轮转。读第 i 个文件之前先等待第 i−2 个缓冲的上传事件，读完后立即在独立非阻塞流上发起 `cudaMemcpyAsync` 并记录事件；第 i 个文件的分块解析直接用该缓冲，因此不必再保留整段主机副本。`WarmupStaging()` 在 `DB::Open` 时按 64 MiB 预先锁定两块缓冲。

**效果**（2M 条 100 B 值、32 MiB 输出文件）

| 指标 | 改动前 | 改动后 |
|---|---|---|
| 单次大作业合计（965 240 条、4 输入文件） | 139.6 ms | 117.3 ms |
| 其中合并段 | 42.0 ms | 37.0 ms |
| 端到端 compaction 中位数 | 429.4 ms | 382.5 ms |
| 相对 CPU 后端比值（成对中位数） | 1.92 | 1.96 |

小作业（341 167 条、2 输入文件）合计 46.6 ms，其中读入 4.5 ms、上传 2.5 ms；上传耗时降至原来的三分之一，说明第二次拷贝已被前一次读入覆盖。

**正确性**：`./test/run_tests.sh correctness` 8 项通过。

**遗留**：合并段 37 ms 中，各计时项之和约 22 ms（读入 14、上传 2.5、核函数 0.5、记录回传 3.7），另有约 15 ms 未归属，集中在设备缓冲区分配与首次使用的隐式同步，需进一步定位。

## 29. 合并段内未归属耗时的定位（2026-11-14）

**问题**：合并段 37 ms 中，各计时项之和只有 22 ms，另有约 15 ms 无法归属，且随记录数增长。

**定位过程**

1. 在 `Stats` 中增加 `other_ms`，等于合并总时长减去全部子计时，直接暴露未归属部分。大作业上该值为 12.5 至 14.2 ms，小作业仅 1.7 ms，与记录数成正比。
2. 第一处来源是主机侧逐条校验：合并结果回传后，主机循环检查每条记录的关键字段，一百万条约 10 ms。改为设备端 `ValidateRecords` 内核，把越界标志写入设备上的一个整数，主机只读回一个值。
3. 第二处来源是设备缓冲的重复分配：`ArenaGet()` 只按精确大小申请，作业规模微增就会 `cudaFree` 加 `cudaMalloc`。改为按 1.5 倍预留。
4. 第三处是一处隐蔽的缺陷：新增的越界标志使用 arena 槽位 18，而该槽位已被设备端裁剪阶段的保留标志数组占用。槽位被裁剪阶段重新分配后，标志指针悬空，`cudaMemset` 报 `invalid argument`。此前因槽位容量恰好足够而未暴露。改用独立槽位 31 后问题消失。

**结果**

| 指标 | 改动前 | 改动后 |
|---|---|---|
| `other_ms`（大作业） | 12.5 至 14.2 ms | 1.0 ms |
| 合并段（317 755 条、2 输入文件） | 约 11.3 ms | 10.3 ms |
| 端到端 compaction（2M × 100 B）中位数 | 382.5 ms | 368.4 ms |
| 相对 CPU 后端比值（成对中位数） | 1.96 | 2.04 |

**教训**：设备缓冲的槽位编号是隐式契约，新增缓冲必须避开已有槽位；这类冲突不会导致编译错误，只在特定执行路径上表现为驱动错误或静默错误，因此每次新增槽位都应在常量表中登记。

**正确性**：`./test/run_tests.sh correctness` 8 项通过。

## 30. 写盘耗时拆分与双写线程（2026-11-14）

**拆分**：在 `GpuFileWriter` 内分别计时 `Append` 与 `Sync`。一次大作业（965 240 条、4 个输出文件）的写盘共 71.5 ms，其中写入页缓存 45.4 ms、落盘同步 25.8 ms；小作业（341 167 条、2 个文件）为 26.4 ms，其中 17.2 ms 与 9.0 ms。写盘既不是纯带宽，也不是纯同步，两者各占约三分之二与三分之一。

**改动**：写线程由一条改为两条，第 i 个文件的落盘同步与第 i+1 个文件的写入同时进行。数量可用 `LEVELDB_GPU_WRITERS` 覆盖，便于在同一时间窗内对照。文件号分配与 `pending_outputs_` 登记仍在主线程，`Finish()` 等待全部线程退出。

**效果**（同一时间窗内交替，各 3 轮）

| 写线程数 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位数 |
|---|---|---|---|---|
| 1 | 418.9 ms | 419.9 ms | 399.1 ms | 419.1 ms |
| 2 | 328.1 ms | 335.7 ms | 335.6 ms | 335.6 ms |

双写线程较单写线程快 25%。大作业合计由 124.8 ms 降至 99.9 ms，收尾排空由 48.9 ms 降至 20.1 ms。

**正确性**：`./test/run_tests.sh correctness` 8 项通过。

**注意**：该时段系统负载均值 4.0，CPU 后端读数明显偏高（同一配置由 742 ms 升至 817 至 916 ms），因此本节的比值只用于同窗对照，绝对数不出现在对外表格中。

## 31. 设备端 Bloom 过滤器：实现完成但默认关闭（2026-11-14）

**目标**：原先配置了过滤器策略的合并会整体回退 CPU，而实际部署几乎都会开 Bloom，这决定了设备路径能否用于真实配置。

**实现**：`cuda/sst_encode.{h,cu}` 增加过滤器参数。设备端只负责数据块，过滤器块按 `TableBuilder` 的调用次序在主机重建：每条记录按数据块顺序交给 `FilterBlockBuilder`，每个数据块写完后以该块之后的文件偏移调用一次 `StartBlock`，最后 `Finish()`。元数据块增加 `filter.<策略名>` 条目，过滤器块排在数据块之后、元数据块之前。`db/db_impl.cc` 把 `options_.filter_policy` 传给编码器；`gpu_compat` 增加 `--bloom_bits` 参数用于比对。

**结果**：关闭过滤器的表与开启过滤器的表都能被 LevelDB 正常读取；开启过滤器时，`gpu_compat` 在一次完整 `CompactRange` 后内容校验值与 CPU 路径一致（316 134 条记录、36 671 544 字节），设备端生成 35 张表。

**缺陷**：同条件下重复运行 5 次，其中 1 次进程崩溃（SIGSEGV）；不开启过滤器的同批 5 次全部通过。崩溃不可稳定复现，`compute-sanitizer` 报 0 个内存错误，`gdb` 下运行 4 次均未复现，属于对时序敏感的竞争或越界。已排查的两处可疑点（释放暂存缓冲前未同步在飞的异步拷贝、暂存流与默认流的顺序）修复后仍未消除。

**处置**：`RunGpuCompaction` 恢复对过滤器的拒绝，带过滤器的表继续走 CPU 路径，编码器的过滤器实现与测试入口保留。在定位之前不启用，避免把不确定的崩溃风险带进主路径。

**后续**：可疑点集中在过滤器块构建与文件尾部拼装的主机侧逻辑，以及编码器内核与外层异步拷贝之间的交互。下一步用 `cuda-gdb` 或逐次打开同步点二分定位。

**补充排查（同日）**

| 假设 | 试验 | 结果 |
|---|---|---|
| 暂存缓冲在异步拷贝在飞时被释放 | 释放前同步事件 | 崩溃率不变 |
| 暂存流与默认流的顺序 | 改用同步拷贝、阻塞流 | 崩溃率不变 |
| 主机堆损坏 | `MALLOC_CHECK_=3` 运行 4 次 | 未报堆错误 |
| 固定内存反复释放是诱因 | 改为只退休不释放 | 崩溃率反而升高（6 次中 5 次失败） |
| 设备端越界 | `compute-sanitizer memcheck` | 0 个内存错误 |

`gdb` 抓到的一次崩溃显示：崩溃线程是执行 CUDA 调用的合并线程，栈帧全部位于 `libcuda.so`，没有落到工程代码里，说明驱动在内部数据结构上出错，而非工程代码的指针越界。复现率约三成，且与过滤器带来的文件尺寸变化相关（关闭过滤器时 5 次全过）。

当前处置不变：pinned 暂存默认不启用；过滤表默认走设备路径，复现时用 `LEVELDB_GPU_NO_FILTER=1` 强制回退 CPU 对比。

**定位与修复（2026-11-14 晚）**

`gpu_compat` 的崩溃在 `gdb` 下无法稳定复现，改为在进程内安装 `SIGSEGV` 处理函数并用 `backtrace_symbols_fd` 打印栈，问题随即稳定可见：

```
libcuda.so.1(+0x37e752) -> cuMemcpyHtoD_v2 -> cudart cudaMemcpy -> gpu_compat(+0x4fbd0) -> leveldb::DBImpl::RunGpuCompaction
```

崩溃发生在主机存储到显存的同步拷贝内部，栈上没有工程代码的帧，与内核无关。另一条证据来自主机侧：旧版 `StageRun()` 调用 `RandomAccessFile::Read(0, fsize, &s, nullptr)` 后再 `memcpy`，`util/env_posix.cc` 的 `PosixRandomAccessFile::Read` 直接以空 `scratch` 调用 `pread`，返回的切片可能指向不可写区域，`gdb` 抓到的 `__memmove_avx_unaligned_erms` 崩溃即由此产生。

处置分三步：

1. `StageRun()` 直接读入暂存缓冲（`Read(..., reinterpret_cast<char*>(dst))`），去掉中间缓冲与第二次拷贝；
2. 暂存拷贝失败不再 `abort`，改为置位 `gpu_merge::GpuFailed()` 并返回错误，`RunGpuCompaction` 将其映射为 `Status::NotSupported`，本次合并回退 CPU；
3. 暂存缓冲改为可分页内存，固定内存暂存开关已移除。

压力测试（`gpu_compat --bloom_bits=10`，完整 `CompactRange`，每次重新复制数据目录）：

| 暂存方式 | 运行次数 | 崩溃 | 说明 |
|---|---|---|---|
| 固定内存（旧） | 12 | 2 | 另有若干次软失败回退 |
| 可分页（新默认） | 15 | 0 | 全部 `IDENTICAL` |

固定内存路径下 `cuMemcpyHtoD` 偶发故障与驱动相关；可分页路径在本机 15 次全部通过。代价是主机到显存带宽由 12.0 GB/s 降至约 8.9 GB/s，单次合并多约 0.7 ms，占端到端不足 0.3%。

过滤器因此默认启用：`RunGpuCompaction` 只在 `LEVELDB_GPU_NO_FILTER=1` 时拒绝带过滤器的表；`test/run_tests.sh` 增加第 9 项用例「CPU与GPU后端合并结果一致（Bloom过滤器）」。

## 32. 显存预算与超限回退（2026-11-14）

**目标**：合并所需显存为输入字节数与三份记录数组（每记录 40 B）之和，超过预算时应当回退 CPU，而不是让显存分配失败或触发驱动异常。

**实现**：`cuda/gpu_merge.{h,cu}` 增加 `SetMemoryBudget()`、`OverBudget()` 与静态预算（默认 6 GiB）；`Merge()` 在 `CountBlocks` 得到记录数后计算 `raw_total + 3 * total * sizeof(DRec)`，超限时置位 `g_over_budget` 并返回错误，`RunGpuCompaction` 将其映射为 `Status::NotSupported`，本次合并走 CPU 路径。`Options::gpu_memory_budget_bytes` 提供配置入口，`LEVELDB_GPU_BUDGET_MB` 可在测试中覆盖。

**验证**：`gpu_compat --bloom_bits=10`，预算置 16 MiB 时 15 次合并全部回退（日志 15 条 `gpu merge failed: inputs need 98 MiB of device memory, budget is 16 MiB`），内容校验值仍与 CPU 路径一致，工具报告 `GPU_WAS_NOT_USED`；恢复默认预算后设备端生成 140 张表，`IDENTICAL`。

**结论**：超限合并由崩溃风险转为可预期回退，为后续按显存分块（P5 主体）提供了判定依据。当前该检查位于输入上传之后，浪费一次上传；分块实现后应改为在读取前按索引估算。

**判定前移**

上一步的预算判定发生在 `CountBlocks` 之后，此时输入已上传到显存。表中条目至少包含 16 字节 user key 与 8 字节标签，因此 `raw_total / 24` 是记录数上界，所需显存的上界为 `raw_total + 3 × 记录数 × 40 B`。该判定移到 `StageRun` 之前：预算 16 MiB 时日志为 `inputs need 196 MiB of device memory, budget is 16 MiB`，不再发生上传；默认预算下输出仍为 `IDENTICAL`。上界按最小条目推算，本数据集精确值 98 MiB、上界 196 MiB，故该上界仅用于拦截量级超限的合并，精确判定仍由记录数已知后那一步完成。

## 33. 按显存分块流水（2026-11-14）

**目标**：单个 level 的输入字节数超过 `Options::gpu_memory_budget_bytes` 时，按 user key 范围分块执行合并，使设备端驻留量不超过预算，并保持与 CPU 路径相同的内容校验值。

**范围规划**：`gpu_merge::PlanRanges()` 用 `Table` 迭代器对全部输入做一次 k 路归并，按 `InternalKeyComparator` 次序读取记录；user key 变化且当前累计估算值超过预算的 90% 时，将该 user key 作为下一范围的起始边界。估算式为 `Σ(内部键 + 值 + 32 B) + 3 × 记录数 × 40 B`。边界取 user key 而非数据块 separator，保证同一 user key 的全部版本落在同一范围。

**范围合并**：`gpu_merge::MergeRange()` 读取每个输入文件的 footer 与 index block，按 separator 的 user key 排除范围外的数据块；只读取 `[first, last]` 覆盖的字节区间，按 4 KiB 页对齐后上传，构造 `BlockDesc` 并调用 `MergeBlocks()`。边界块可能带出范围外的记录，合并完成后按 user key 过滤。

**集成**：`RunGpuCompaction()` 在 `input_bytes > budget` 时先规划范围，再逐范围执行合并、版本裁剪、输出切分与设备端编码；`GpuFileWriter` 与累计统计位于范围循环外。任一步失败时删除本次已提交的输出并清除 `pending_outputs_`，再决定回退 CPU。

**主机侧验证**：数据集 `test/data/db` 的目录大小为 195 MiB，其中 15 张 SST 共 170 MiB，含 1 540 045 条记录；预算 64 MiB 时 `PlanRanges()` 给出 7 个边界、8 个范围，前 7 个范围各 218 834 条，最后一个范围 8 207 条，记录总数守恒。

**构建与单元测试**：`ninja -C build-gpu gpu_compat` 与 `ninja -C build-gpu leveldb_tests` 通过；`leveldb_tests` 运行 211 项，209 项通过，跳过 2 项压缩偏移用例（系统缺 snappy 与 zstd）。

**未完成**：运行环境缺少 `/dev/nvidia*` 设备节点，`nvidia-smi` 无法与驱动通信，`gpu_compat` 在 `cudaMalloc` 处报 `no CUDA-capable device is detected`。分块路径的 `gpu_compat` 内容校验、2 GB level 的显存占用与 nsys 重叠率尚未测量。

## 34. GPU 恢复后的 P5 对比测量（2026-11-15）

**环境**：RTX 4080 Laptop 12 GB，驱动 580.178.04，CUDA 13.1；CPU governor 为 powersave，实测频率约 2.9 GHz；GPU SM 频率 1 500 MHz；系统负载均值 3.4。

**正确性**：`./test/run_tests.sh correctness` 通过 9 项，失败 0 项；默认预算下 `gpu_compat` 生成 140 张 SST，内容校验值为 `0ee84d8d155a00b9`。`LEVELDB_GPU_BUDGET_MB=64` 时同一数据集（1 264 473 条、146 678 868 字节）仍输出 `IDENTICAL`，GPU 生成 141 张 SST。

**2M 条、100 B 值、32 MiB 输出文件，CPU 与 GPU 交替 3 轮**

| 轮次 | CPU 后端 compact | GPU 后端 compact | 比值 |
|---|---|---|---|
| 1 | 663.2 ms | 418.9 ms | 1.58 |
| 2 | 861.5 ms | 662.7 ms | 1.30 |
| 3 | 956.8 ms | 657.5 ms | 1.45 |
| 中位数 | 861.5 ms | 657.5 ms | 1.45 |

**64 MiB 预算的分块路径**：同一配置下三次读数为 1 280.3 ms、724.4 ms、1 107.3 ms，中位数 1 107.3 ms；CPU 中位数 861.5 ms 为其 0.78 倍，默认预算 GPU 中位数 657.5 ms 为其 0.59 倍。分块路径的规划、逐范围启动与逐范围写盘构成额外开销。

**无其他 CUDA 进程时的复测**

复测前确认 `nvidia-smi --query-compute-apps` 无输出，GPU 利用率 0%，系统负载 1.6。此前 2.2 GB 的 GPU 读数伴随其他进程运行，现予替换。

| 规模 | CPU 后端 compact | GPU 后端 compact | 比值 |
|---|---:|---:|---:|
| 5M 条 | 1 896.2 ms | 1 210.2 ms | 1.57 |
| 20M 条（2.2 GB） | 7 171.8 ms | 4 632.6 ms | 1.55 |

20M 条复测中 GPU 后端完成，LOG 中无 `run count out of range` 回退，仅一条小合并因低于 8 MiB 门槛走 CPU。写入阶段同一轮为 CPU 3.036 µs/op、GPU 2.115 µs/op。

**2.2 GB 单次作业的耗时分项**（`LEVELDB_PROFILE_COMPACTION=1`，449 条 GPU 合并记录）

| 分项 | 合计 |
|---|---:|
| merge | 15.8 s |
| encode | 12.4 s |
| disk | 61.6 s |
| append | 19.4 s |
| sync | 42.1 s |
| finish | 20.9 s |

末段 508 400 条记录的合并中，merge 19 ms、encode 16 ms、sync 58 至 79 ms、disk 86 至 106 ms。设备端归并与编码合计约 35 ms，落盘同步为 58 至 79 ms。瓶颈位于输出文件的 `Sync` 与写盘收尾，不在合并内核。

**结论**：无其他 CUDA 进程时，2.2 GB 输入的 GPU 后端为 CPU 的 1.55 倍，5M 条为 1.57 倍；2M 条的交替测量为 1.45 倍。瓶颈为输出文件的 `Sync` 与写盘收尾，设备端归并与编码只占单次作业的约三分之一。64 MiB 分块路径的规划、逐范围启动与逐范围写盘构成额外开销，适用于超过显存的输入，不适用于追求峰值吞吐。历史 2.18 倍在 CPU 固定 3.5 GHz、GPU 固定 1 500 MHz 条件下测得；本次 CPU 处于 powersave 约 2.9 GHz，绝对读数不可直接比较。

## 35. 输出写盘并发调优（2026-11-15）

**改动**：`GpuFileWriter` 默认写线程由 2 增至 4，任务队列深度由 4 增至 8。编码器提供 8 个固定暂存槽，队列深度与槽位数一致；`LEVELDB_GPU_WRITERS` 与 `LEVELDB_GPU_WRITE_DEPTH` 可覆盖两项取值。

**5M 条、100 B 值、32 MiB 输出文件，新旧默认值成对交替 9 轮**

| 配置 | compact 中位数 | 范围 |
|---|---:|---:|
| 写线程 2、深度 4 | 964.3 ms | 639.0 至 1 282.9 ms |
| 写线程 4、深度 8 | 808.4 ms | 546.9 至 961.5 ms |

中位数下降 16.2%，9 轮中 8 轮新配置更快。同一时段 CPU 后端 3 轮为 1 900.3、2 419.0、2 188.3 ms，中位数 2 188.3 ms；GPU 后端 3 轮为 1 058.1、712.5、837.9 ms，中位数 837.9 ms；GPU 为 CPU 的 2.61 倍。

**2.2 GB 输入（20M 条）**

| 配置 | compact |
|---|---:|
| 写线程 2、深度 4、32 MiB 输出 | 4 849.9 ms |
| 写线程 4、深度 8、32 MiB 输出 | 4 870.5 ms |
| 写线程 4、深度 8、64 MiB 输出 | 3 863.0 ms |
| CPU、64 MiB 输出 | 7 092.0 ms |

大作业的写线程并发未带来收益，落盘带宽已饱和。输出文件由 32 MiB 增至 64 MiB 后，GPU 后端下降 20.7%，相对 CPU 为 1.84 倍。该取值属于 `max_file_size` 调优；第 36 节将其设为 GPU 路径默认值。

**Profile**（5M 条，末段 2 033 600 条记录、7 个输出文件）：merge 82.6 ms、encode 57.5 ms、sync 57.1 ms、disk 149.8 ms、finish 15.3 ms、total 176.3 ms。写线程收尾由 40 至 58 ms 降至 15.3 ms；落盘仍为最大单项。

**正确性**：`./test/run_tests.sh correctness` 9 项通过，失败 0 项；`gpu_compat` 在 64 MiB 预算下仍为 `IDENTICAL`。

**结论**：四写线程与深度 8 降低小作业的收尾等待，5M 条中位下降 16.2%；2.2 GB 作业受每文件 `fdatasync` 与磁盘带宽限制，需增大输出文件或减少同步次数，写线程数不再起作用。

## 36. GPU 输出文件大小与暂存方式（2026-11-15）

**改动**：新增 `Options::gpu_compaction_max_file_size`，默认 64 MiB；GPU 路径取该值与 `max_file_size` 的较大者，0 表示只使用 `max_file_size`。`db_bench` 增加 `--gpu_max_file_size`。暂存恢复 pageable 同步拷贝；不再把 pinned 作为默认路径。

**5M 条、100 B 值、5 组配置、4 轮交替（pageable，中位数）**

| 配置 | compact |
|---|---:|
| 32 MiB 输出 | 792.7 ms |
| 64 MiB 输出 | 677.7 ms |
| 64 MiB 输出、32 KiB 块 | 698.3 ms |
| 64 MiB 输出、pivots 512 | 711.7 ms |
| 64 MiB 输出、pivots 2048 | 708.7 ms |

64 MiB 输出较 32 MiB 下降 14.5%，为唯一稳定收益；块大小与 pivot 数的差异落在噪声范围内。`LEVELDB_GPU_PIVOTS` 保留为实验开关，默认 1024。

**默认配置复测（5M 条、64 MiB 输出）**：GPU 三次为 783.9、1 327.0、804.2 ms，中位数 804.2 ms；CPU 两次为 2 016.8、2 384.1 ms，中位数 2 200.5 ms；GPU 为 CPU 的 2.74 倍。CPU 侧显式传入 `--max_file_size=67108864`，与 GPU 默认值一致。

**2.2 GB 输入（20M 条、64 MiB 输出）**：GPU 两次为 6 416.2、8 710.7 ms，CPU 一次为 6 919.9 ms。该组读数受系统负载与页缓存影响，GPU 未稳定胜出；此前 32 MiB 输出下的 4 632.6 ms 不再作为本轮结论。

**pinned 暂存的负结果**：将 pinned 设为默认后，`gpu_compat` 连续 5 次压力运行出现 1 次 `exit=139`（驱动 MMU 故障）与 2 次 `MISMATCH`，GPU 生成 134 张表。pinned 暂存在该 GeForce 驱动上不可靠；pageable 同步拷贝在相同压力下未复现。固定内存暂存开关已移除，默认路径为 pageable。

**正确性**：`./test/run_tests.sh correctness` 9 项通过、失败 0；`gpu_compat` 默认预算生成 8 张 SST 且 `IDENTICAL`，64 MiB 预算下生成 141 张且 `IDENTICAL`。

**结论**：64 MiB 输出减少每文件 `fdatasync` 与写线程调度次数，5M 条下稳定降低约 14.5%；2.2 GB 作业仍受磁盘与系统负载支配，当前数据不足以支持稳定倍数。pinned 暂存的性能读数伴随数据损坏，全部作废。

## 37. 大作业输出上限、输入预取与调度评估（2026-11-15）

**自适应输出上限**：`RunGpuCompaction()` 在输入字节数不小于 1 GiB 且当前输出上限小于 128 MiB 时，将本次合并的 `max_file_size` 提升至 128 MiB。小于 1 GiB 的作业维持 64 MiB。20M 条、100 B 值、128 MiB 输出的两次测量为 5 328.3、6 502.4 ms；同条件 64 MiB 输出为 6 416.2、8 710.7、8 898.0 ms。默认自适应路径复测一次为 9 427.9 ms，磁盘可用空间降至 5.7 GiB，页缓存与写回压力明显，该读数不单独作为收益依据。大作业的每次 `fdatasync` 覆盖更多数据，落盘收尾次数下降；测量受系统负载影响，5M 条默认路径不受该分支影响。

**5M 条默认路径复测**：`fillrandom` 1.828 µs/op，`compact` 746.3 ms；CPU 基线中位 2 200.5 ms，GPU 约为 2.95 倍。

**输入预取负结果**：在 `Merge()` 中为输入文件增加第二个 pageable 缓冲，并用 `std::thread` 预读下一文件，与当前文件的 `LoadRun()`、H2D 重叠。5M 条三次为 1 144.1、1 479.4、1 009.1 ms，中位 1 144.1 ms；回退后的三次为 838.5、1 241.8、899.6 ms，中位 899.6 ms。预取线程与 staging 拷贝争用内存带宽与页缓存，未产生收益；代码已回退，默认路径仍为单缓冲同步 staging。`posix_fadvise` 方案未进入构建，不计入结果。

**零拷贝映射路径的缺陷**：`LEVELDB_GPU_MAP=1` 原先将注册后的主机映射地址直接作为设备指针传给内核。该路径在 `gpu_compat` 的 146 MB 数据集上曾显示 `IDENTICAL`，但在 `db_bench` 的 5M/2M 数据集上出现 `GPU compaction dropped every record`，输出文件仅数 MB；改用 `cudaMemcpy` 从映射页复制到设备缓冲区后，2M 条输出恢复为 139 MB，`gpu_compat` 仍为 `IDENTICAL`。映射加复制路径的 2M 条 `compact` 为 789.8 ms，与 pageable staging 相当，未显示收益；默认仍为 pageable 单缓冲。直接别名路径不得启用。

**MLFQ 与 CPU/GPU 协同执行评估**：当前 `DBImpl` 只有单个后台 compaction 线程，`MaybeScheduleCompaction()` 仅决定是否投递一次 `BGWork`，不存在作业队列、优先级字段或可抢占的 kernel。MLFQ 依赖按时间片轮转与抢占，GPU kernel 一旦启动即运行至完成，故 MLFQ 无法直接应用。可替代方案为作业级准入：在合并开始前按输入规模、显存余量与 GPU 占用选择 CPU 或 GPU 后端；该方案不改变单次合并的内部流水，收益取决于 GPU 是否被其他进程占用。同一次合并内的 CPU/GPU 并行只能按 user key 范围切分，复用 `PlanRanges()` 与 `MergeRange()`，但 CPU 侧需要独立的范围 compaction、输出文件编号与 `compact->outputs` 加锁，以及 `ShouldStopBefore` 状态隔离；本轮未实现。

**当前结论**：本轮落地的稳定项为 64 MiB 默认输出、1 GiB 以上自适应 128 MiB、四写线程/深度 8 与 pageable 同步暂存；预取未带来可验证收益，保持未启用。正确性套件 9 项通过，失败 0 项。按 user key 范围的 CPU/GPU 并行见第 38 节；MLFQ 仍未实现。

## 38. CPU/GPU 范围并行（2026-11-15）

**实现**：
- `Compaction::CloneForRange(max_output_file_size)` 复制输入文件、祖父文件与输出上限，重置 `level_ptrs_`、`grandparent_index_`、`seen_key_`、`overlapped_bytes_`，使 CPU 线程拥有独立的裁剪与切文件状态。克隆对象引用同一 `Version`，析构时释放引用。
- `DBImpl::RunCpuRangeCompaction()` 用 `versions_->MakeInputIterator()` 建立迭代器，按 `[begin,end)` 跳过范围外键，复用 `OpenCompactionOutputFile()` 与 `FinishCompactionOutputFile()` 写出 SST；去重、snapshot 与墓碑规则与 CPU 路径一致。该函数只按输出上限切分，不调用 `ShouldStopBefore()`，因此输出文件边界可与 CPU 路径不同，内容不变。
- `RunGpuCompaction()` 在输入不小于 256 MiB 且设置 `LEVELDB_GPU_CPU_PERCENT` 时，用 `PlanRanges()` 以 64 MiB 为目标切分 user key 范围；前 `percent%` 的范围交给 CPU 线程，其余由 GPU 主线程处理。两路输出按 `smallest` 排序后统一由 `InstallCompactionResults()` 安装。失败时 CPU 输出删除文件并擦除 `pending_outputs_`，GPU 输出由 `abort_gpu()` 清理。
- 默认 `LEVELDB_GPU_CPU_PERCENT=0`，保持原路径；该开关仅用于实验与按负载启用。

**正确性**：

| 数据集 | 记录数 | 字节数 | 内容校验值 | GPU 表数 | 结果 |
|---|---:|---:|---|---:|---|
| 5M 条、100 B | 3 162 914 | 366 898 024 | `df2318ff21ed24fa` | 43 | `IDENTICAL` |
| 20M 条、100 B | 12 676 936 | 1 470 524 576 | `599bdd3f8966dc3c` | 150 | `IDENTICAL` |

`./test/run_tests.sh correctness` 9 项通过、失败 0 项。

**性能（5M 条、100 B、64 MiB 输出，3 轮交替）**：

| 配置 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位 |
|---|---:|---:|---:|---:|
| CPU | 2 241.6 ms | 2 219.2 ms | 3 525.1 ms | 2 241.6 ms |
| GPU | 1 075.9 ms | 1 542.9 ms | 1 704.3 ms | 1 542.9 ms |
| CPU 25% + GPU 75% | 1 129.4 ms | 1 574.9 ms | 1 618.1 ms | 1 574.9 ms |

**性能（20M 条、100 B、64 MiB 输出，3 轮交替）**：

| 配置 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位 |
|---|---:|---:|---:|---:|
| CPU | 11 239.8 ms | — | — | — |
| GPU | 8 206.6 ms | 4 924.4 ms | 7 597.0 ms | 7 597.0 ms |
| CPU 25% + GPU 75% | 7 514.3 ms | 8 018.9 ms | 7 251.3 ms | 7 514.3 ms |

5M 条下 CPU 25% 的中位较纯 GPU 高 2.1%，未显示收益；20M 条下中位低 1.1%，小于轮间波动，不能作为稳定优势。GPU 第 2 轮 4 924.4 ms 为孤立低值，与页缓存和负载有关。测量期间系统负载 3.0 至 4.4，磁盘可用 15 至 19 GB。CPU 范围输出改用 64 MiB 上限后复测一次为 8 397.5 ms，仍落在上述波动内。

**调度结论**：CPU/GPU 范围并行已可用且内容正确，但收益取决于 CPU 与 GPU 的单字节吞吐比以及磁盘争用；在 GPU 明显快于 CPU 的 5M 数据上，划出 CPU 范围不具收益。MLFQ 仍未实现：`DBImpl` 只有单个后台 compaction 线程，GPU kernel 不可按时间片抢占，缺少可轮转的作业队列；本轮只实现范围级静态划分，未实现多级队列与老化。

## 39. 多后台 compaction 与 CPU/GPU 作业调度（2026-11-15）

**实现**：
- `Options::compaction_threads` 指定后台 compaction worker 数，取值 1 至 8，默认 1；`Options::gpu_job_percent` 指定自动 compaction 分配给 GPU 的百分比，取值 0 至 100；当时默认 100，后续在 §40 改为 -1 自动选择。`SanitizeOptions()` 对两者限幅。
- `DBImpl` 的 `background_compaction_scheduled_` 改为计数，`MaybeScheduleCompaction()` 在无 memtable 与手动任务时把 worker 补至设定值。每个普通 compaction 在 `PickCompaction()` 后登记输入 user key 闭区间；与活动区间重叠时置 `compaction_retry_blocked_`，待活动区间清空后重试。手动 `CompactRange()` 先置 `manual_waiting_` 并等待 worker 归零，取得独占后只投递一个任务。
- `CompactionState` 增加 `bool use_gpu`；`DoCompactionWork()` 仅在 `use_gpu` 为真时进入 `RunGpuCompaction()`，否则执行 CPU 路径。普通作业按 `gpu_job_percent` 轮转选择后端，手动作业固定使用所选后端。
- `gpu_merge` 与 `sst_encode` 使用进程级设备缓冲与 staging 槽，不能并发调用；`RunGpuCompaction()` 由 `gpu_compaction_mutex_` 串行化。CPU 作业与一个 GPU 作业可以同时运行。
- `db_bench` 增加 `--compaction_threads`、`--gpu_job_percent`；`gpu_compat` 增加 `--compaction_threads`，CPU 侧固定单线程。

**正确性**：

| 数据集 | 配置 | 记录数 | 字节数 | 内容校验值 | GPU 表数 | 结果 |
|---|---|---:|---:|---|---:|---|
| 2M 条、100 B | 2 worker，50% GPU | 1 264 473 | 146 678 868 | `0ee84d8d155a00b9` | 12 | `IDENTICAL` |
| 5M 条、100 B | 3 worker，50% GPU | 3 162 914 | 366 898 024 | `df2318ff21ed24fa` | 24 | `IDENTICAL` |

`./test/run_tests.sh correctness` 9 项通过、失败 0 项；`build-cpu/leveldb_tests` 209 项通过，2 项压缩偏移测试因缺少 snappy/zstd 跳过。生成库的 `LOG` 无 error，L0/L1 compaction 正常完成。

**性能（2M 条、100 B，`fillrandom`，同批交替 5 轮）**：

| 配置 | 中位 | 轮次范围 |
|---|---:|---:|
| CPU，1 worker | 2.632 µs/op | 1.913 至 2.807 |
| CPU，2 worker | 2.735 µs/op | 1.841 至 2.755 |
| CPU 1 + GPU 1（50% 作业） | 2.193 µs/op | 1.875 至 2.221 |

混合路径相对纯 CPU 单 worker 的中位吞吐比为 `2.632 / 2.193 = 1.20`，即提高约 20.0%，单次耗时降低约 16.7%；5 轮中混合均快于纯 CPU。CPU 双 worker 相对单 worker 无增益，说明该差值来自 GPU 作业而非单纯增加 CPU 并发。

**性能（5M 条、100 B，`fillrandom`，同批交替 3 轮）**：

| 配置 | 中位 | 轮次范围 |
|---|---:|---:|
| CPU，1 worker | 3.970 µs/op | 2.762 至 4.064 |
| CPU，2 worker | 4.010 µs/op | 3.563 至 4.050 |
| CPU 1 + GPU 1（50% 作业，3 worker） | 2.728 µs/op | 2.554 至 2.805 |
| GPU，2 worker，100% | 2.368 µs/op | 2.333 至 2.396 |

混合路径相对纯 CPU 单 worker 的中位吞吐比为 `3.970 / 2.728 = 1.46`，即提高约 45.5%，单次耗时降低约 31.3%；3 轮中 2 轮快于纯 CPU，第 1 轮基本持平。相对纯 GPU，混合路径慢约 15.2%，纯 GPU 仍是吞吐上限。追加的 5M 条 2 worker 混合（1 CPU + 1 GPU）复测为 2.208、2.599、2.578 µs/op，中位 2.578；同批纯 CPU 为 3.407、3.919、3.758 µs/op，中位 3.758，比值 1.46，与 3 worker 结论一致。第 3 个 worker 未带来额外收益。

**基线口径**：CPU+GPU 方案回答“在 CPU 基础上加入 GPU 是否更快”，应以纯 CPU 为基线；纯 GPU 数据回答“CPU 作业是否给 GPU 路径增加负担”，不能替代前一个基线。并发 compaction 与单作业路径争用同一 NVMe 写回和页缓存；CPU 作业增加完成时间尾部，GPU 作业由互斥锁串行。测量期间系统负载 1.1 至 3.0，GPU 空载。4 worker、50% GPU 的 2M 条压力测试完成，`fillrandom` 为 2.042 µs/op，内容校验仍为 `IDENTICAL`。

**结论**：多 worker 与作业级 CPU/GPU 选择已实现且内容正确，默认保持 `compaction_threads=1`；`gpu_job_percent` 在 §40 改为 -1，默认按输入大小、活动作业与显存选择后端。分级队列、老化与 kernel 抢占未实现；当前调度只解决“哪些 compaction 可并行、每个作业用哪个后端”，不等价于 MLFQ。



## 40. 动态后端选择与并发正确性修复（2026-11-15）

**目标**：取消固定 50% 的后端划分，按输入大小、活动作业数、设备空闲显存与显存预算选择 CPU 或 GPU；同时修复多 worker 暴露的并发问题。

**实现**：
- `Options::gpu_job_percent` 默认改为 -1。取值 -1 时调用 `DBImpl::ChooseGpuBackend()`；0 至 100 仍为固定比例，手动作业固定使用所选后端。
- `ChooseGpuBackend()` 读取 `CompactionInputBytes()`、`active_cpu_compactions_`、`active_gpu_compactions_`、`gpu_merge::DeviceFreeMemory()` 与 `gpu_merge::MemoryBudget()`。估算需求为输入字节的 4 倍，要求不超过空闲显存与显存预算。
- 选择规则：GPU 空闲且作业不小于 32 MiB 时选 GPU；作业较小但已有 CPU 作业且不小于 `gpu_compaction_min_bytes` 时选 GPU，使两个引擎配对；否则 CPU 未满时选 CPU，CPU 已满且 GPU 空闲时选 GPU。
- `BackgroundCompaction()` 在 `CompactionState` 构造前打印 `Compaction backend` 日志，记录后端、输入字节与活动 CPU/GPU 作业数。
- `db_bench` 的 `--gpu_job_percent` 默认值改为 -1，接受 -1 至 100。

**并发正确性修复**：
- `Env::Schedule()` 的 POSIX 实现只有一个后台线程，worker 计数增加但任务仍串行。`MaybeScheduleCompaction()` 改用 `env_->StartThread()` 投递每个 compaction worker；`background_compaction_scheduled_` 继续计数，析构时等待归零。
- `VersionSet::PickCompaction()` 增加 `filter` 参数，按 compact pointer 顺序逐个构造候选并调用 `CompactionRangeIsFree()`；重叠候选被跳过，不再让第二个 worker 取到与活动作业重叠的输入后阻塞全部 worker。
- `VersionSet::LogAndApply()` 增加 `install_mutex_`，串行化从 `current_` 构建新版本到写 MANIFEST 的整个过程。该函数在写 MANIFEST 时会释放数据库互斥锁；两个 compaction 并发安装时，后安装者可能用旧 `current_` 覆盖前者的编辑，导致 MANIFEST 引用已删除文件。
- `CompactMemTable()` 增加 `compacting_mem_` 标志。`WriteLevel0Table()` 在构建表时释放数据库互斥锁；另一个 worker 可在该窗口再次进入 `CompactMemTable()`，两个线程同时操作同一个 `imm_`。标志保证同一时刻只有一个 worker 构建不可变 memtable。
- `RemoveObsoleteFiles()` 在存在活动 compaction 范围时直接返回；最后一个 compaction 注销范围后再执行删除。并发 compaction 的输入文件可能在另一个作业安装新版本后变为 obsolete，但仍被当前作业读取。

**性能（2M 条、100 B，`fillrandom`，同批交替 5 轮）**：

| 配置 | 轮次（µs/op） | 中位 |
|---|---|---:|
| CPU，1 worker | 2.686、2.611、2.688、2.954、3.060 | 2.688 |
| GPU 后端，2 worker，自动 | 2.068、2.269、2.033、2.192、1.897 | 2.068 |

按中位计算，自动路径吞吐为纯 CPU 的 `2.688 / 2.068 = 1.300` 倍，提高约 30.0%；单次耗时降低约 23.1%。

**性能（5M 条、100 B，`fillrandom`，同批交替 3 轮）**：

| 配置 | 轮次（µs/op） | 中位 |
|---|---|---:|
| CPU，1 worker | 2.905、4.144、3.432 | 3.432 |
| GPU 后端，2 worker，自动 | 2.310、2.172、2.387 | 2.310 |

按中位计算，自动路径吞吐为纯 CPU 的 `3.432 / 2.310 = 1.486` 倍，提高约 48.6%；单次耗时降低约 32.7%。同一轮固定 50% 混合为 2M 2.193、5M 2.578 µs/op，自动选择均更快。

**正确性**：
- `./test/run_tests.sh correctness` 9 项通过、失败 0 项；`build-cpu/leveldb_tests` 209 项通过，2 项压缩偏移测试因缺少 snappy/zstd 跳过。
- 2M 自动路径生成库与 CPU 库经 `gpu_compat` 比较，均 1 264 473 条、146 678 868 B，校验值 `0ee84d8d155a00b9`，`IDENTICAL`。
- 5M 自动路径生成库与 CPU 库比较，均 3 162 914 条、366 898 024 B，校验值 `df2318ff21ed24fa`，`IDENTICAL`；该轮 GPU 生成 59 张表。
- 测量期间系统负载 4.3 至 4.7，GPU 空载，根分区可用 18 至 20 GB。

**补充测量**：2M 条、4 worker 的 `fillrandom` 为 1.948 µs/op；随后 `compact` 为 806.2 ms，CPU 与 GPU 库的内容校验值均为 `0ee84d8d155a00b9`，GPU 侧已完成合并，`gpu_compat` 报告未再生成 GPU 表。20M 条自动路径单次 `fillrandom` 为 3.058 µs/op，468 个 GPU 作业、309 个 CPU 作业，生成 5163 张表；该轮未做内容复核。

**结论**：动态选择已替代固定比例，默认 `gpu_job_percent=-1`、`compaction_threads=1`；显式设置 `--compaction_threads=2` 至 `8` 时多个 compaction 可并行。分级队列、等待老化与 kernel 抢占仍未实现；20M 条自动路径需重复测量与内容复核。

## 41. kernel 级剖析与编码融合（2026-11-15）

**目标**：在设备端编码与合并内核上实施共享内存、寄存器复用、向量化与 kernel 融合；先用 nsys 与 ncu 定位热点。

**测量限制**：初测时 `ncu --set basic` 报 `ERR_NVGPUCTRPERM`，当前用户无 GPU 性能计数器权限；`sudo` 需要密码且审批已禁用，故首轮只有 nsys 与源码分析。后续用户以 root 补测，硬件指标见本节末尾。

**nsys 基线**（2M 条、100 B、GPU 后端、1 worker）：

| kernel | 时间占比 | 调用次数 | 总时间 | 平均 |
|---|---:|---:|---:|---:|
| `BlockTrailerKernel` | 63.0% | 14 | 16.38 ms | 1.17 ms |
| `EncodeEntriesKernel` | 15.5% | 14 | 4.02 ms | 287 µs |
| `DecodeAll` | 6.3% | 7 | 1.63 ms | — |
| `ScatterSlices` | 3.4% | — | — | — |
| `BucketRank` | 3.2% | — | — | — |
| `CountBlocks` | 2.7% | — | — | — |
| `ScatterKept` | 2.0% | — | — | — |

基线的 `BlockTrailerKernel` 为一线程处理一个数据块，块内 CRC 串行查表；`EncodeEntriesKernel` 为一个 warp 处理一个 entry，lane 0 串行写 header 与 key。

**编码与 CRC 优化**：
- `BlockTrailerKernel` 改为一 warp 处理一个数据块。块内按 256 B 切成最多 32 段，每段由一条 lane 计算 CRC；4 条 64 B 流交错查表以提高指令级并行；段 CRC 由 lane 0 用预计算的 GF(2) 移位矩阵按顺序合并。CRC 表放入共享内存，每个 CUDA block 加载一次。
- 数据块起始的 `BlockTrailerKernel` 启动配置由 128 线程改为 256 线程，使每个 CUDA block 覆盖 8 个数据块，摊薄 CRC 表加载与 `__syncthreads` 开销。
- `EncodeEntriesKernel` 的 header 与 key 写入由 lane 0 改为 lane 0 至 2 写 varint、前 `key_len` 条 lane 并行写 key；value 仍由整个 warp 按 32 字节步长拷贝。
- 新增 `FusedEncodeKernel`：一个 CUDA block 处理一个数据块，先将全部 entry 写入动态共享内存，再在共享内存上写 restart 数组并计算 CRC，最后一次性拷贝到输出。编码与 trailer 由两个 kernel 合并为一个，省去输出块的第二次全局读。
- 融合路径默认启用；数据块大于 48 KiB 时回退原两 kernel 路径，避免超过动态共享内存上限；`LEVELDB_GPU_NO_FUSED=1` 可强制关闭融合路径用于对照。

**缺陷记录**：融合 kernel 首次接入时未调用 `EnsureCrcShift()`，`kCrcShift64`/`kCrcShift256` 仍为 0，`gpu_compat` 报 `Corruption: block checksum mismatch`；补齐初始化后 9 项正确性全部通过。

**kernel 时间**（2M 条、100 B，nsys）：

| 路径 | 编码相关 kernel | 调用次数 | 总时间 | 平均 |
|---|---|---:|---:|---:|
| 两 kernel | `EncodeEntriesKernel` + `BlockTrailerKernel` | 18 | 11.27 ms | 626 µs |
| 融合（初版） | `FusedEncodeKernel` | 18 | 7.79 ms | 433 µs |
| 融合 + copy/CRC 重叠 | `FusedEncodeKernel` | 18 | 7.27 ms | 404 µs |

编码与 trailer 合计由 11.27 ms 降至 7.27 ms，下降约 35.5%；其中融合初版贡献 30.9%，copy/CRC 重叠再贡献约 6.7%。

**端到端**（`fillrandom`，同批交替，GPU 后端、1 worker）：

| 数据集 | 两 kernel 中位 | 融合中位 | 变化 |
|---|---:|---:|---:|
| 5M 条、100 B，3 轮 | 2.500 µs/op | 2.431 µs/op | -2.8% |
| 2M 条、100 B，5 轮 | 2.161 µs/op | 2.021 µs/op | -6.5% |

5M 三条融合路径均低于两 kernel 路径；2M 五轮中三轮更低、两轮更高，差异主要来自磁盘与主机调度。copy/CRC 重叠后另一次 5M 批次中位 2.267 µs/op，该批负载与前批不同，只作趋势参考，不替换表中的受控结论。kernel 时间下降未按同比例传导到端到端，原因是输出落盘、主机准备与 fsync 仍占主要部分。

**正确性**：`./test/run_tests.sh correctness` 9 项通过、失败 0 项；`gpu_compat` 默认预算与 64 MiB 预算均 `IDENTICAL`；`build-cpu/leveldb_tests` 209 项通过，2 项压缩偏移测试因缺少 snappy/zstd 跳过。

**结论**：编码与 trailer 已融合，块拷贝与 CRC 已重叠，编码相关 kernel 时间下降约 35.5%；端到端下降 2.8% 至 6.9%，受 I/O 与主机路径限制。`DecodeAll`/`CountBlocks` 的重复解析、`BucketRank` 的 pivot 二分、`ScatterSlices` 的二次搬运尚未融合或重写，列为后续候选。

**ncu 补测（2026-11-15）**：用户以 root 运行 ncu 后取得硬件指标。采集对象为 `gpu_compat` 的 64 MiB 预算路径，内容校验仍为 `IDENTICAL`，共 7 张 SST。`--launch-count=4` 的首轮采集覆盖 `CountBlocks` 两次、`DecodeAll` 一次、`ScatterSlices` 一次；随后以 `--kernel-name regex:FusedEncodeKernel` 定向采集融合编码 kernel。

| kernel | 耗时 | Grid × Block | 实际占用率 | Issue Slots | DRAM 吞吐 | 主要问题 |
|---|---:|---|---:|---:|---:|---|
| `CountBlocks` | 253.3 / 68.9 µs | 190 × 128 / 48 × 128 | 25.4% / 8.0% | 4.1% / 3.8% | 29.0% / 25.6% | 96% 全局 sector 为额外传输，warp 内 32 条 lane 访问相距一个块大小的地址 |
| `DecodeAll` | 167.1 µs | 48 × 128 | 8.1% | 4.7% | 14.2% | 48 个 block 少于 58 个 SM；局部内存占 L1TEX sector 的 21%；90% 全局访问未合并 |
| `ScatterSlices` | 29.9 µs | 10,240 × 256 | 63.2% | 34.8% | 69.1% | 68% 全局访问未合并；整体已接近正常区间 |
| `FusedEncodeKernel`（主 launch） | 394.4 µs | 4,927 × 128 | 95.1% | 49.2% | 17.6% | ALU 吞吐 54.6%，barrier 等待占 44%，共享内存 2.3 路 bank 冲突占 25%，线程分歧占 32% |
| `FusedEncodeKernel`（尾 launch） | 46.6 µs | 93 × 128 | 13.3% | 7.8% | 2.8% | 仅 0.13 个完整 wave，输出文件过小 |

`FusedEncodeKernel` 的平均每 warp 活跃线程数为 14.65，说明 128 线程中大量 lane 在 header/key 分支上处于非活跃状态；最后一个 barrier 等待 CRC 的 3 个 warp 也贡献了主要 stall。融合 kernel 因此不是 DRAM 带宽瓶颈，而是 ALU、共享内存冲突与 barrier 共同限制。

**基于 ncu 的两项后续改动**：
- 将融合 kernel 的线程数改为可由 `LEVELDB_GPU_FUSED_THREADS` 设置，取值 32、64、128、256；entry 循环按实际 warp 数推进。64 线程版本的 `gpu_compact` 输出仍为 `IDENTICAL`，5M 条 5 组配对中位 2.396 µs/op，128 线程为 2.462 µs/op，64 线程低约 2.7%，但 5 组中仅 3 组更快，差异落在轮间波动内；默认仍为 128。
- 将输出块拷贝与 CRC 计算重叠：restart 写完后由 1 至 3 个 warp 直接拷贝 `shared` 到输出，warp 0 同时计算 CRC 并写 trailer，删除最后一个 `__syncthreads()`。`gpu_compact` 在 128/64 线程下均为 `IDENTICAL`，`./test/run_tests.sh correctness` 9 项通过。nsys 中融合 kernel 平均由 433 µs 降至 404 µs，18 次总时间由 7.79 ms 降至 7.27 ms，下降约 6.7%；编码与 trailer 相对两 kernel 路径的累计降幅由 30.9% 扩大到 35.5%。

共享内存 bank 冲突与未合并访问仍是后续可改项，但 value 与 key 的写入起点不保证 4 B 对齐，直接改为 `uint32_t` 或 `uint4` 写入存在对齐限制；`DecodeAll` 的 21% 局部内存访问与 `CountBlocks` 的 96% 额外 sector 需要重构解码循环。

针对上述两项各做了一次实现尝试，均未保留：

- `CountBlock`：计数路径只解析 varint 与条目边界，不重建 24 B 键，也不写局部键数组。`gpu_compat` 与 9 项正确性通过；2M 条 `fillrandom` 为 2.024 µs/op，与改动前 2.021 至 2.068 µs/op 同量级，未观察到稳定收益，已回退。
- 寄存器键解码：将 `DecodeBlock` 的 `unsigned char key[24]` 改为 3 个 64 位寄存器字，去掉动态下标局部数组，`gpu_compat` 内容一致。同一二进制交替 A/B，2M 条旧实现中位 2.003 µs/op、新实现 1.971 µs/op，新实现快约 1.6%；5M 条旧实现 2.211、新实现 2.204，差异约 0.4%，均落在轮间波动内。局部内存访问下降被寄存器分支与指令数抵消，端到端无可重复收益，已回退；`DecodeAll` 与 `CountBlocks` 保持原实现。


## 42. P6 固定负载矩阵与 G5 重叠率（2026-11-15）

**方法**：同一二进制、同一块 NVMe、GPU 空载；`db_bench --benchmarks=fillrandom,compact --value_size=100 --compression=0`。CPU 组 `--compaction_backend=0 --compaction_threads=1`；GPU 组 `--compaction_backend=1 --compaction_threads=1 --gpu_job_percent=100`；动态组 `--compaction_backend=1 --compaction_threads=2 --gpu_job_percent=-1`。2M 与 5M 各 3 轮，20M 各 2 轮。`fillrandom` 为每操作微秒数，端到端总耗时按 `fillrandom×N + compact` 计算；`compact` 行为整库合并的总微秒数。未固定 CPU 频率，保留轮间波动。

**固定负载结果（中位）**：

| 数据量 | 后端 | fillrandom (µs/op) | compact (ms) | 端到端总耗时 (s) | 相对 CPU |
|---|---|---:|---:|---:|---:|
| 2M 条 | CPU | 1.776 | 903.2 | 4.46 | 1.00 |
| 2M 条 | GPU | 1.860 | 594.5 | 4.31 | 1.03 |
| 2M 条 | 动态 2 worker | 1.912 | 438.6 | 4.26 | 1.05 |
| 5M 条 | CPU | 3.836 | 4 045.8 | 23.23 | 1.00 |
| 5M 条 | GPU | 2.049 | 1 032.7 | 11.28 | 2.06 |
| 5M 条 | 动态 2 worker | 2.062 | 2 411.2 | 12.72 | 1.83 |
| 20M 条 | CPU | 5.979 | 13 215.7 | 132.81 | 1.00 |
| 20M 条 | GPU | 2.942 | 4 422.2 | 63.27 | 2.10 |
| 20M 条 | 动态 2 worker | 4.376 | 6 458.3 | 93.98 | 1.41 |

20M GPU 两轮差异较大：端到端分别为 51.4 s 与 75.1 s，中位 63.27 s；CPU 两轮为 132.2 s 与 133.4 s。2M 与 5M 的 GPU 路径端到端分别为 CPU 的 1.03 倍与 2.06 倍；20M 按中位为 2.10 倍，按较好一轮为 2.58 倍。动态路径在 2M 略快于纯 GPU，在 5M 与 20M 均慢于纯 GPU，原因是 CPU worker 与 GPU 作业竞争同一块 NVMe 与 page cache，范围规划与输出安装也占用主机时间。

**4 worker 补充**：2M 两条动态 4 worker 为 1.669/1.637 µs/op，compact 513/678 ms，端到端 3.90 s；5M 为 2.247/2.524 µs/op，compact 3 136/3 021 ms，端到端 15.01 s。4 worker 在 2M 优于 2 worker，在 5M 反而更慢，说明 worker 数超过“一个 CPU 合并器加一个 GPU 合并器”后主要增加争用。

**20M 内容复核**：保留 CPU 与 GPU 各一份 20M 数据库，执行 `LEVELDB_GPU_BUDGET_MB=9000 gpu_compat --db_cpu=/tmp/content_cpu --db_gpu=/tmp/content_gpu`。两侧均为 12 676 936 条、1 470 524 576 B，内容校验值 `599bdd3f8966dc3c`，GPU 生成 34 张 SST，输出 `IDENTICAL`。

**G5 重叠率**：对 2M 条 GPU 路径执行 `nsys profile --trace=cuda`，从 `cuda_gpu_trace` 提取 kernel 与 memcpy 区间并求并集。kernel 忙时 45.5 ms，memcpy 忙时 320.6 ms，两者交集 0 ms，活动跨度 366.2 ms。`overlap/min(kernel,memcpy)=0%`，`overlap/span=0%`。当前 GPU 路径按范围同步 staging：整段 H2D、归并、编码、回写依次执行，没有 chunk 双缓冲，因此 G5 的“H2D/计算/D2H 重叠率 ≥70%”未达成。该项属于 P5 设计中的 chunk 流水，不在现有范围分块路径内。

**结论**：固定负载下，GPU 后端的端到端优势随数据量增大而显现，5M 为 2.06 倍，20M 中位 2.10 倍；2M 基本持平。动态多 worker 适合 CPU-only 或 GPU 不能独占的部署，但在大作业上低于纯 GPU。P5 的功能与内容验证完成，G5 的 DMA 重叠率仍是未达成项；P6 的 YCSB、写放大与 P99 尚未纳入本轮矩阵。

## 43. 动态调度判据修正（2026-11-15，未锁频，数据作废）

本节数据采集时 CPU 频率未锁定，2M/5M/20M 的端到端数据受频率调节影响，不再作为结论。锁频复测见第 44 节；本节保留判据修正过程与缺陷记录。

第 42 节的动态组在 20M 条上为 93.98 s，纯 GPU 为 63.27 s。日志显示 468 个 GPU 作业与 309 个 CPU 作业，CPU 作业集中在大输入范围，成为合并尾部。原因有两项：

- `ChooseGpuBackend()` 用 `need = bytes * 4` 与 `gpu_memory_budget_bytes`（默认 6 GiB）比较。20M 条单个 compaction 输入超过 1.5 GB 时，估算需求超过 6 GiB，作业被分到 CPU；纯 GPU 组使用 `gpu_job_percent=100` 绕过该判断，由 `PlanRanges()` 按显存分块。
- GPU 忙时，只要 CPU 槽位未满就选择 CPU，未区分输入大小。`compaction_threads=2` 时 CPU 槽位为 1，第二个作业无论多大都进入 CPU，与 GPU 作业争用同一 NVMe 与 page cache。

**判据修正**：

- 删除整作业的 `need = bytes * 4` 预算判断。GPU 路径对超预算输入调用 `PlanRanges()`/`MergeRange()` 分块；`ChooseGpuBackend()` 仅保留三条规则：输入小于 `gpu_compaction_min_bytes` 时返回 false；`DeviceFreeMemory()` 已知且小于 256 MiB 时返回 false；其余返回 true。
- GPU 忙时，`VersionSet::PickCompaction(filter)` 只接受输入小于 `gpu_compaction_min_bytes`（默认 8 MiB）且 CPU 槽位未满的候选；没有合格候选时置 `compaction_retry_blocked_`，不再占用第二个 worker 等待 GPU 锁。
- `MaybeScheduleCompaction()` 的 memtable 分支允许临时多一个 worker，避免写停顿等待被 GPU 锁串行化的作业；`WriteLevel0Table()` 增加 `table_number` 出参，`CompactMemTable()` 在 `LogAndApply()` 之后才擦除 `pending_outputs_`，修复 L0 表在安装前被 `RemoveObsoleteFiles()` 删除的 `NotFound` 故障。
- `Options::gpu_job_percent` 的注释改为：`-1` 时 GPU 可用则不低于阈值的作业走 GPU，GPU 忙时仅低于阈值的短作业走 CPU；0 至 100 为固定比例。

**5M 条、100 B、64 MiB 输出，同批交替 3 轮（负载约 4）**：

| 后端 | fillrandom (µs/op) | compact (ms) | 端到端 (s) |
|---|---:|---:|---:|
| GPU 1 worker | 1.497 | 1 458.0 | 8.94 |
| 动态 2 worker | 1.511 | 1 385.0 | 8.94 |

动态日志只有 2 个 CPU 作业，其余为 GPU。两条路径端到端相同。

**2M 条、100 B，同批交替 3 轮**：

| 后端 | fillrandom (µs/op) | compact (ms) | 端到端 (s) |
|---|---:|---:|---:|
| GPU 1 worker | 1.699 | 450.2 | 3.85 |
| 动态 2 worker | 1.723 | 766.5 | 4.21 |

动态组一轮受负载 4.4 影响，compact 为 952.9 ms；另两轮为 766.5 ms 与 483.4 ms。中位仍高于纯 GPU 约 9.5%，该差异不作为稳定结论。

**20M 条、100 B，两组次序相反的单轮**：

| 运行次序 | 纯 GPU 端到端 | 动态 2 worker 端到端 |
|---|---:|---:|
| GPU 先、动态后 | 44.49 s | 56.76 s |
| 动态先、GPU 后 | 58.09 s | 47.12 s |
| 两组中位 | 51.29 s | 51.94 s |

两组合并后差异约 1.3%，落在轮间波动内。旧动态 93.98 s 的尾部退化已消除；动态路径不再把大作业分给 CPU，也不会在 GPU 忙时堆积等待 GPU 锁的 worker。

**结论**：修正后，动态 2 worker 在 5M 与 20M 上与纯 GPU 持平，2M 受单轮负载影响慢约 9.5%；动态路径不再出现大作业被误分到 CPU 的尾部。GPU 空闲时纯 GPU 仍是吞吐上限，动态路径的用途是 GPU 被其他进程占用或部署仅有 CPU 与一块共享 GPU 的场景，而非在 GPU 空闲时超过纯 GPU。

**正确性**：最终阈值改动后重新执行 `./test/run_tests.sh correctness`，9 项通过、失败 0；`build-cpu/leveldb_tests` 209 项通过，2 项压缩偏移测试跳过；`git diff --check` 通过。20M 内容复核仍为 12 676 936 条、1 470 524 576 B、校验值 `599bdd3f8966dc3c`，`IDENTICAL`。

**未完成**：MLFQ 的分级队列、老化与 kernel 抢占仍未实现；G5 的 chunk 流水与 ≥70% 重叠率未达成；P6 的 YCSB、写放大与 P99 尚未复测。

## 44. CPU 锁频后的复测（2026-11-15）

第 43 节采集时 CPU 频率未锁定，`scaling_min_freq` 与 `scaling_max_freq` 未固定，2M/5M/20M 的端到端数据受频率调节影响。复测时将 CPU 固定为 3.5 GHz，GPU 空载，同一二进制与同一块 NVMe；CPU 组 `compaction_backend=0, compaction_threads=1`，GPU 组 `compaction_backend=1, compaction_threads=1, gpu_job_percent=100`，动态组 `compaction_backend=1, compaction_threads=2, gpu_job_percent=-1`。2M 与 5M 各 3 轮，20M 两组次序相反的单轮。

**2M 条、100 B，3 轮中位**：

| 后端 | fillrandom (µs/op) | compact (ms) | 端到端 (s) | 相对 CPU |
|---|---:|---:|---:|---:|
| CPU 1 worker | 2.417 | 1 190.8 | 6.02 | 1.00 |
| GPU 1 worker | 1.383 | 666.0 | 3.43 | 1.76 |
| 动态 2 worker | 1.397 | 397.6 | 3.19 | 1.89 |

**5M 条、100 B，3 轮中位**：

| 后端 | fillrandom (µs/op) | compact (ms) | 端到端 (s) | 相对 CPU |
|---|---:|---:|---:|---:|
| CPU 1 worker | 3.616 | 3 953.6 | 22.03 | 1.00 |
| GPU 1 worker | 1.554 | 1 080.8 | 8.85 | 2.49 |
| 动态 2 worker | 1.496 | 1 106.8 | 8.59 | 2.56 |

**20M 条、100 B，两组次序相反的单轮**：

| 运行次序 | 纯 GPU 端到端 | 动态 2 worker 端到端 |
|---|---:|---:|
| GPU 先、动态后 | 38.37 s | 39.47 s |
| 动态先、GPU 后 | 41.79 s | 41.65 s |
| 两组中位 | 40.08 s | 40.56 s |

CPU 单 worker 为 131.31 s；20M 的 GPU 与动态相对 CPU 分别为 3.28 倍与 3.24 倍。动态与纯 GPU 在 20M 上相差约 1.2%，落在轮间波动内。

**结果解释**：

- 2M 上动态比纯 GPU 快约 7.0%。GPU 组 `gpu_job_percent=100` 将 29 个 compaction 全部交给 GPU，其中包含多个小于 8 MiB 的小作业；小作业的设备 staging、H2D、kernel 启动与 D2H 固定开销占比高。动态组把 2 个小于 8 MiB 的作业交给 CPU，GPU 只处理大作业，因此端到端缩短。
- 5M 上动态仅快约 2.9%，因为小作业占比下降，CPU 只接管 2 个作业。
- 20M 上动态慢约 1.2%。该轮 477 个 GPU 作业、44 个 CPU 作业；CPU 作业的输入都小于 8 MiB，数据量占比低，第二个 worker 与额外文件同步的收益不足以抵消开销。
- 动态路径没有让 CPU 参与大作业的 key 范围合并。若让 CPU 接管大范围，两侧写入同一块 NVMe，输出总字节数不变，CPU 的单位字节耗时又高于 GPU；此前的范围并行实验没有稳定收益。当前 GPU 路径的主要等待来自输入 staging、H2D、输出 `fdatasync` 与写盘，而不是 GPU ALU 饱和。增加一个 CPU 合并器不能增加磁盘带宽，也不能消除这些等待。

**结论**：锁频后动态路径相对纯 CPU 为 1.89 倍、2.56 倍、3.24 倍；相对纯 GPU 为 +7.0%、+2.9%、-1.2%。收益来自“小作业交给 CPU”，上限由小作业占比决定；大作业仍应由 GPU 处理。若目标是 GPU 空闲时的峰值吞吐，纯 GPU 仍是上限；动态调度适用于 GPU 被占用或大小作业混合的场景。

**正确性**：锁频复测前执行 `./test/run_tests.sh correctness`，9 项通过；`build-cpu/leveldb_tests` 209 项通过；`git diff --check` 通过。

## 45. 设备端记录直编（2026-11-16）

目标为去掉合并记录从设备回传、主机重建 24 B 内部键与三组索引数组的步骤，使设备端的 `DRec` 直接进入数据块编码。

**实现**：

- `cuda/gpu_merge.h` 新增 `DeviceRecords` 与 `MergeDevice()`；`Merge()`/`MergeBlocks()` 增加可选设备记录输出。设备裁剪开启且调用方只要设备记录时，不执行记录 D2H，`stats->d2h_records_ms` 为 0。
- `cuda/sst_encode.h` 新增 `EncodeRecord`、`RecordBlock`、`RecordPlan`、`BuildRecordPlan()`、`ReleaseRecordPlan()` 与 `GpuEncodeTableFromPlan()`。
- `cuda/sst_encode.cu` 的 `PlanFixedBlocksKernel` 按固定 entry 组并行规划数据块，每组 24 B 键与 256 B 值的最坏情况负载不超过 `block_size`；主机只回读块元数据、首末键与块大小，并在主机计算文件内偏移。`EncodePlanKernel` 从 `EncodeRecord` 生成 header、键、值与 restart 数组，CRC 与块拷贝复用融合路径的逻辑。
- 数据块边界与 `TableBuilder` 不再逐条一致；内容、索引语义与 SST 格式保持一致。`filter_policy` 非空、输入按显存分块（`bounded`）或设备裁剪关闭时回退原路径。
- 默认启用，设置 `LEVELDB_GPU_NO_RECORD_ENCODE=1` 可关闭。

**正确性**：

- `gpu_compat --db_cpu=/tmp/defcpu --db_gpu=/tmp/defgpu`：两侧 1 264 473 条、146 678 868 B、校验值 `0ee84d8d155a00b9`，GPU 生成 6 张表，`IDENTICAL`；日志为 `(gpu) record-encoded`。
- `./test/run_tests.sh correctness`：9 项通过、失败 0；`leveldb_tests` 209 项通过。
- 5M 规模在默认记录路径下完成构建与 compact，未出现内容错误。

**compact 段耗时**（`db_bench --benchmarks=compact --use_existing_db=1`，同一份源库复制后成对运行，GPU 后端、1 worker）：

| 数据量 | 原编码三次 (ms) | 中位 | 记录直编三次 (ms) | 中位 | 中位变化 |
|---|---:|---:|---:|---:|---:|
| 2M 条、100 B | 857.6 / 855.6 / 821.4 | 855.6 | 1 197.1 / 728.1 / 715.1 | 728.1 | -14.9% |
| 5M 条、100 B | 1 905.4 / 1 232.1 / 1 192.9 | 1 232.1 | 1 641.8 / 1 024.9 / 1 115.4 | 1 115.4 | -9.5% |

2M 的第一次记录直编为冷启动，明显高于后两次；表中仍按三次中位统计。记录直编把 40 B 记录的 D2H 与主机 ikeys 重建移到设备端，2M/5M 的 compact 段分别下降约 14.9% 与 9.5%。

**未完成**：20M 规模的记录直编尚未重复测量；记录路径的 plan 数组未纳入显存预算统计；`GpuEncodeTableFromPlan` 的块组大小固定为 13 条（4 KiB 块），更大块或不同值长度下需重新评估。

## 46. 输出文件大小与 YCSB 冒烟（2026-11-16）

**20M 输出文件大小**：源库 1.6 GB，记录直编默认，`db_bench --benchmarks=compact --use_existing_db=1 --num=20000000 --compaction_backend=1`。负载 6.5，CPU 3.45 GHz。

| 输出上限 | 记录直编 (ms) | 原编码 (ms) |
|---|---:|---:|
| 128 MiB | 13 078.3 | 13 440.6 |
| 256 MiB | 14 811.8 | 12 790.4 |

四组差异落在负载波动内，256 MiB 未显示稳定收益；该轮不作为第 2 项的最终结论。第 48 节将默认改为 8 MiB，输入不小于 1 GiB 时 64 MiB。

**YCSB workload a 冒烟**：2M 条、100 B、4 线程、200k ops。

| 后端 | 加载 (ops/s) | 运行 (ops/s) | avg (µs) | p50 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 2 219 340 | 599 499 | 5.4 | 4 | 20 | 1 180 |
| GPU | 2 003 596 | 514 069 | 6.3 | 4 | 22 | 30 680 |

该规模下 GPU 读路径慢约 14%，p99 略差；max 受单次长尾影响。仅为冒烟，不替代完整 YCSB、写放大与 P99 矩阵。

## 47. YCSB 矩阵与写放大（2026-11-16）

完整矩阵由 `test/eval_matrix.py ycsb` 生成，原始表在 `docs/eval.md`，用时 367 s。数据集为 2M×100 B 与 500k×1 KB；CPU 与 GPU 各用相同二进制、同一块 NVMe，GPU 空载。

**2M×100 B、单线程、1M ops**：

| 负载 | CPU ops/s | GPU ops/s | GPU/CPU | p99 CPU (µs) | p99 GPU (µs) |
|---|---:|---:|---:|---:|---:|
| A | 470 011 | 463 330 | 0.986 | 7 | 7 |
| B | 704 538 | 706 780 | 1.003 | 3 | 3 |
| C | 750 060 | 776 131 | 1.035 | 3 | 2 |
| D | 667 418 | 676 576 | 1.014 | 4 | 4 |
| E | 70 162 | 70 287 | 1.002 | 27 | 27 |
| F | 366 526 | 371 629 | 1.014 | 9 | 10 |

**2M×100 B、8 线程、800k ops**：A 至 F 的 GPU/CPU 为 0.960、0.936、1.041、0.977、0.947、1.004；p99 差异不超过 6 µs。

**500k×1 KB、8 线程、600k ops**：A 至 F 的 GPU/CPU 为 0.964、1.024、1.001、0.983、0.907、0.995；负载 E 的 GPU 为 205 684 ops/s，CPU 为 226 838 ops/s。

**读写比扫描**：2M×100 B、8 线程下 GPU/CPU 在 0.93 至 1.00 之间；500k×1 KB、8 线程 20:80 的 p99 为 CPU 281 µs、GPU 1 082 µs，其余比例差异小于 5%。

**写放大**：`db_bench --benchmarks=fillrandom,stats`，2M×100 B、`--compression=0`，逻辑数据约 221.3 MB。按 `leveldb.stats` 各层 Write(MB) 求和：CPU 213+297+391=901 MB，约 4.07 倍；GPU 213+211+982=1 406 MB，约 6.35 倍。GPU 输出文件为 64 MiB，CPU 为默认 2 MiB，文件边界与重叠层数不同；该值包含全部后台 compaction，不包含 WAL。

**结论**：YCSB 吞吐多数在 ±6% 内，GPU 在 2M 单线程 A 与 500k 1KB E 上分别低 1.4% 与 9.3%；p99 多数持平，500k 1KB 20:80 的 GPU p99 明显偏高。GPU 写放大约为 CPU 的 1.56 倍，后续应优先比较相同输出文件大小下的写放大。

## 48. 写放大修正：记录块边界与输出文件大小（2026-11-16）

**`gpu_compaction_max_value_size` 口径**：该选项限制单条记录的 value 字节数，不限制数据集总字节数。`RunGpuCompaction()` 在进入设备路径前读取首个输入记录，value 超过阈值即返回 `NotSupported` 并整体回退 CPU。设备记录直编的 `BuildRecordPlan()` 按固定 entry 组规划数据块，4 KiB 块按最坏 256 B value 取 13 条一组；1 KB value 会使单块超过 4 KiB，因此 1 KB 数据集仍回退 CPU。该回退属于块规划约束，不是 GPU 编码器不能处理更大 value。

**记录路径的 grandparent 约束**：`db/db_impl.cc` 的 record 分支此前只按 `max_file_size` 切分输出，未调用 `Compaction::ShouldStopBefore()`；CPU 路径在 grandparent 边界调用该函数。缺少该约束会让输出文件覆盖更多 grandparent，后续层重复重写。修正为在记录块循环中按块首 24 B 内部键调用 `ShouldStopBefore()`，返回 true 时在当前块前 flush。

**默认输出大小**：GPU 路径默认由 64 MiB 改为 8 MiB；输入不小于 1 GiB 时使用 64 MiB；取消原 128 MiB 提升。8 MiB 用于小作业，减少文件与 grandparent 的重叠；64 MiB 用于大作业，减少每文件同步次数。

**2M 条、100 B、`fillrandom`，3 轮**：

| 后端 | fillrandom (µs/op) | 各层 Write 合计 (MB) | 写放大 |
|---|---:|---:|---:|
| CPU | 3.096 / 2.269 / 2.350 | 907 / 939 / 935 | 4.10 至 4.24 |
| GPU 默认 8 MiB | 1.831 / 1.719 / 1.713 | 1 032 / 1 110 / 1 051 | 4.66 至 5.02 |

GPU 写放大由 64 MiB 时的约 6.35 倍降至约 4.8 倍，fillrandom 中位约快 37%（2.350 对 1.719 µs/op）。该统计取 `fillrandom` 结束时的 `leveldb.stats`，后台 compaction 可能尚未全部结束，绝对值只用于同批比较。

**5M 条、100 B、同一源库复制后 `compact`，GPU 后端**：

| 输出上限 | 第一组 (ms) | 第二组 (ms) |
|---|---:|---:|
| 8 MiB | 855.7 | 1 301.7 |
| 64 MiB | 1 788.4 | 1 777.0 |

8 MiB 在两组均更快，说明此规模下减少 grandparent 重叠的收益高于增加 fsync 的次数。

**20M 条、100 B、`fillrandom`**：

| 输出上限 | fillrandom (µs/op) | 各层 Write 合计 (MB) |
|---|---:|---:|
| 8 MiB | 3.561 | 22 969 |
| 64 MiB | 3.091 | 25 755 |

20M 输入约 2.2 GB，8 MiB 产生过多文件，64 MiB 更快；因此保留“不小于 1 GiB 用 64 MiB”的分段规则。

**验证**：`./test/run_tests.sh correctness` 9 项通过、失败 0；`gpu_compat` 默认预算与 64 MiB 预算均 `IDENTICAL`。

**后续（第 49 节）**：已按实际 value 长度动态计算 `entries_per_block`，1 KB value 可以由设备记录直编处理；GPU 写放大仍高于 CPU，YCSB E 的扫描路径仍由 CPU 执行。


## 49. 记录直编的动态块规划与 1 KB value

第 48 节的固定 13 条/块按 256 B 最坏值预留，1 KB value 无法进入记录路径。本节改为按实际最大 value 规划：
- `MaxValueLenKernel` 用 `atomicMax` 扫描全部记录，回读 `max_value`；`entry_bytes = 24 + max_value + 20`，`entries_per_block = max(1, (block_size - 64) / entry_bytes)`。
- 100 B value 为 28 条/块，1 KB value 为 3 条/块；`PlanFixedBlocksKernel` 始终只接受不超过 4 KiB 的块。
- `gpu_compaction_max_value_size` 默认由 256 改为 1024，`db_bench` 与 `gpu_compat` 增加 `--gpu_max_value_size`。

500k 条、1 KB value 的 `gpu_compat` 在两侧均输出 316 134 条、328 779 360 B、校验值 `d7032bf91dd3c07e`，GPU 生成 93 张表，`IDENTICAL`。`fillrandom` 三轮中位为 GPU 7.613 µs/op、CPU 22.390 µs/op，GPU 约为 CPU 的 2.94 倍；GPU 的 LOG 中约 352 至 368 张表标记为 `(gpu) record-encoded`，确认走了设备记录路径。

早期 1 KB 的 YCSB E 读数（GPU 175 005、CPU 210 133 ops/s）不能作为设备路径对比：采集时 `gpu_compaction_max_value_size` 仍为 256，日志中 GPU 表数为 0，两侧实际都由 CPU 生成，差异来自运行顺序与负载。将阈值提高到 1024 后，500k×1 KB 的加载为 CPU 0.960 s、GPU 0.910 s；同一对库的纯 scan 三轮为 146 767/148 586、181 495/187 052、179 042/175 037 ops/s，差异在 -2.2% 至 +3.1% 内。E 负载在同一库上交替 `--compaction_backend=1/0`，两组为 273 787/183 022 与 213 808/211 450 ops/s，未复现 GPU 变慢。此前 16.7% 的结论作废。

2M 条、100 B 的动态规划复测中，GPU 三轮 `fillrandom` 为 1.449/1.321/1.340 µs/op，CPU 为 2.346/2.502/2.481 µs/op；GPU 约快 1.85 倍。该轮 GPU 的 `leveldb.stats` 写入合计为 1 398 MB，CPU 为 912/914/880 MB；统计时后台 compaction 未完全结束，写放大数值只作同批趋势，不作为最终结论。

**2M 条、100 B、同一 8 MiB 输出上限的 compact 复测**：CPU 三次为 816.0/810.8/788.8 ms，中位 810.8；GPU 两次为 332.4/331.7 ms，约 2.45 倍。此前“2M 1.52 倍”来自旧输出配置与旧编码路径，不再是当前默认。

**验证**：第 49 节改动后 `./test/run_tests.sh correctness` 9 项通过，`leveldb_tests` 209 项通过。
