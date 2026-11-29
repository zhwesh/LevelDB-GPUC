# 测试目录

本目录存放GPU存储引擎的测试程序与测试数据，用于验证DMA传输、SST解码、GPU合并与设备端编码的正确性，并测量各模块的性能。

## 目录结构

```
test/
├── README.md          本说明文件
├── run_tests.sh       测试入口脚本
├── src/               测试程序源代码
│   ├── dma_bench.cu       DMA吞吐与数据一致性测试
│   ├── merge_bench.cu     合并算法对比测试
│   ├── sst_decode.cu      SST解码正确性测试
│   ├── gpu_compact.cu     GPU合并与设备端编码一致性测试
│   ├── gpu_compat.cc      CPU与GPU后端全量合并一致性测试
│   ├── preencode_check.cc 预编码块接口一致性测试
│   └── table.h            测试共用SST读取工具
├── eval_matrix.py      评测矩阵生成脚本
├── bin/               编译产物（由构建生成，不纳入版本控制）
└── data/              测试数据集（由脚本生成，不纳入版本控制）
```

## 前置条件

| 项目 | 要求 |
| --- | --- |
| GPU | 计算能力8.9及以上，显存不少于8 GB |
| CUDA | 13.0及以上，`nvcc`位于`/usr/local/cuda/bin` |
| CPU构建 | `build-cpu/db_bench`与`build-cpu/leveldb_tests`用于生成数据集与回归测试，构建时禁用GPU（纯CPU） |
| 磁盘 | `test/data`约需500 MB |

`build-cpu`的生成命令：

```bash
cmake -S . -B build-cpu -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DLEVELDB_ENABLE_GPU=OFF
ninja -C build-cpu db_bench leveldb_tests
```

`db_bench`与`leveldb_tests`缺失时，数据集无法生成、依赖数据集的用例直接判失败，LevelDB单元测试跳过，其余GPU用例仍可运行。

## 构建

```bash
./test/run_tests.sh --build
```

该命令重新配置`build-gpu`并编译全部测试程序与`db_bench`、`ycsb_bench`，产物写入`test/bin`。单独构建的命令：

```bash
cmake -S . -B build-gpu -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DLEVELDB_BUILD_TESTS=OFF \
    -DLEVELDB_BUILD_BENCHMARKS=ON \
    -DLEVELDB_INSTALL=OFF
ninja -C build-gpu dma_bench merge_bench sst_decode gpu_compact \
    gpu_compat preencode_check db_bench ycsb_bench
```

## 运行

| 命令 | 内容 |
| --- | --- |
| `./test/run_tests.sh` | 正确性、基础性能、写密集与 YCSB 测试 |
| `./test/run_tests.sh correctness` | 仅正确性测试，输出通过项与失败项汇总 |
| `./test/run_tests.sh perf` | 仅基础性能测试，输出各模块测量数据 |
| `./test/run_tests.sh write-pref` | 仅写密集对比（`db_bench`，两个后端），结果写入 `docs/eval.md` |
| `./test/run_tests.sh ycsb` | 仅 YCSB 矩阵（两个后端），结果写入 `docs/eval.md` |
| `./test/run_tests.sh eval` | 写密集与 YCSB 全部评测矩阵，结果写入 `docs/eval.md` |
| `./test/run_tests.sh data` | 重新生成测试数据集 |
| `./test/run_tests.sh --build` | 重新编译后执行全部测试 |

环境变量：

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `LEVELDB_TEST_DMA_MB` | 256 | DMA测试文件大小（MiB） |
| `LEVELDB_TEST_RECORDS` | 10000000 | 合并算法测试的记录数 |

## 正确性用例

| 用例 | 被测程序 | 判据 |
| --- | --- | --- |
| DMA数据一致性（pinned） | `dma_bench --backend=pinned` | 设备端校验和与主机侧一致，输出行末为`,ok` |
| DMA数据一致性（hostmap） | `dma_bench --backend=hostmap` | 同上，覆盖零拷贝路径 |
| GPU解码与迭代器一致 | `sst_decode` | 设备端解码记录的哈希与LevelDB迭代器一致，输出`MATCH` |
| GPU合并与设备端编码逐字节一致（k=4） | `gpu_compact --db=… --files=<4个最大SST> --pivots=1024 --gpu_encode` | 输出文件与CPU `TableBuilder`结果`memcmp`相同，输出`IDENTICAL` |
| GPU合并与设备端编码逐字节一致（k=8） | `gpu_compact --db=… --files=<8个最大SST> --pivots=1024 --gpu_encode` | 同上 |
| 预编码块接口逐字节一致 | `preencode_check` | 追加预编码块后的文件与直接构建结果`memcmp`相同，输出`IDENTICAL` |
| CPU与GPU后端合并结果一致 | `gpu_compat` | 两后端对同一数据库全量合并后的校验值相同，输出`IDENTICAL` |
| CPU与GPU后端合并结果一致（Bloom过滤器） | `gpu_compat --bloom_bits=10` | 同上，覆盖设备端过滤器块路径 |
| LevelDB单元测试 | `build-cpu/leveldb_tests` | 209项通过、2项压缩偏移测试跳过，无失败用例 |

`gpu_compact`的k值取4与8，分别对应小规模与中等规模合并。输入文件之间存在内部键完全相同的记录时，按文件序号决定先后，与`MergingIterator`的结果一致。

## 评测矩阵

`test/eval_matrix.py`（或 `./test/run_tests.sh eval`）依次测量：`db_bench` 的 compaction 段与写入吞吐、YCSB 六个核心负载、以及 9:1 到 1:9 的读写比扫描。compaction 与写入组两个后端交替各测三轮、取中位数；YCSB 组各测两轮、取最大吞吐。数据集为 2M 条 100 B 值与 500k 条 1 KB 值两档。脚本每完成一行即追加写入 `docs/eval.md`，中断后可保留已完成的数据。

`ycsb_bench` 的产物位于 `test/bin/ycsb_bench`，可单独使用：

```bash
test/bin/ycsb_bench --db=/tmp/y --load --num=2000000
test/bin/ycsb_bench --db=/tmp/y --workload=a --num=2000000 --ops=500000 \
    --threads=8 --compaction_backend=1
```

`--workload` 取 a 至 f 对应 YCSB 核心负载；也可用 `--read/--update/--insert/--scan` 直接指定比例。

## 性能用例

| 用例 | 测量内容 | 输出形式 |
| --- | --- | --- |
| DMA吞吐 | 系统读取、固定内存、零拷贝三种路径在4 KiB至16 MiB块大小下的吞吐 | 表：方式、块大小、整体与分阶段吞吐 |
| 合并算法 | 二分定位与采样分区两种算法相对CPU优先队列归并的加速比 | 表：算法、耗时、吞吐、加速比、结果 |
| 真实SST合并 | 4、8、12个输入文件的合并、编码、回写各段耗时与整体对比 | 两张阶段表与一张CPU/GPU对比表 |
| LevelDB基线 | `fillrandom`与`compact`的单位操作耗时与compaction吞吐 | `db_bench`原始输出 |

### DMA吞吐表的列

| 列 | 含义 |
| --- | --- |
| 方式 | 系统读取为`pread`系统调用；固定内存为`pinned`缓冲经PCIe复制；零拷贝为GPU直接读取主机映射页 |
| 块KiB | 单次传输的字节数，零拷贝按整文件一次传输，记为`-` |
| 整体GB/s | 文件字节数除以该方式总耗时 |
| 读取GB/s | 主机侧读文件阶段的吞吐，不含显存传输时为`-` |
| 拷贝GB/s | 主机内存至显存复制阶段的吞吐，无该阶段时为`-` |
| 等待ms | 等待传输完成的累计时间 |
| 校验 | 设备端校验和与主机一致时为`ok`，否则为`MISMATCH` |

### 合并算法表的列

| 列 | 含义 |
| --- | --- |
| 算法 | CPU优先队列为单线程堆归并；二分定位与采样分区为两种GPU归并算法 |
| 耗时 | 合并阶段耗时，不含记录生成与结果校验 |
| 吞吐 | 每秒合并的记录数 |
| 相对CPU加速比 | CPU耗时除以该算法耗时 |
| 结果 | 该算法的输出哈希与CPU结果一致时为`一致` |

### 真实SST合并的输出

三张表分别给出合并阶段、编码与回传阶段的耗时，以及CPU路径与GPU路径的整体对比。合并阶段含显存分配，回写段含内部键重建与文件写入。对比表的加速比按合计时间计算。

性能数据受页缓存、GPU频率与磁盘状态影响，同一命令多次运行的结果存在波动，比较时以同一轮次内的数据为准。

## 数据集

| 文件或目录 | 生成方式 | 规模 |
| --- | --- | --- |
| `data/dma.bin` | `dma_bench --backend=none` | 256 MiB |
| `data/db` | `build-cpu/db_bench --benchmarks=fillrandom` | 约195 MB，2 000 000条记录，键16 B、值100 B、单文件上限8 MiB |

`data/db`由`data`模式重建，其余模式在数据集缺失时自动生成。`dma.bin`的内容由固定种子的伪随机序列生成，同一大小下内容恒定，校验和可复现。

## 单独运行测试程序

四个程序均可独立运行，参数与输出说明见各源文件头部注释。常用命令：

```bash
# 读取真实SST，比较设备端解码与迭代器的哈希
./test/bin/sst_decode --db=test/data/db

# 合并4个SST文件，同时以设备端编码与CPU编码生成输出
./test/bin/gpu_compact --db=test/data/db --files=000005.ldb,000006.ldb \
    --pivots=1024 --gpu_encode --out_gpu=gpu.ldb --out_cpu=cpu.ldb

# 合并算法对比，1亿条记录、8个输入run
./test/bin/merge_bench --records=100000000 --runs=8 --buckets=1024

# DMA零拷贝路径，512 MiB文件、1 MiB块
./test/bin/dma_bench --file=test/data/dma.bin --size_mb=512 \
    --backend=hostmap --chunk_kb=1024
```
