#!/usr/bin/env bash
# LevelDB GPU后端测试入口。
# 用法：
#     ./test/run_tests.sh                # 正确性、性能、写密集与YCSB测试
#     ./test/run_tests.sh correctness    # 仅正确性测试
#     ./test/run_tests.sh perf           # 仅基础性能测试
#     ./test/run_tests.sh write-pref     # 仅写密集对比，写入 docs/eval.md
#     ./test/run_tests.sh ycsb           # 仅YCSB矩阵，写入 docs/eval.md
#     ./test/run_tests.sh eval           # 写密集与YCSB全部评测矩阵
#     ./test/run_tests.sh data           # 重新生成测试数据集
#     ./test/run_tests.sh --build        # 重新编译GPU目标后再运行
# 环境变量：
#     LEVELDB_TEST_RECORDS   性能测试使用的记录数，默认10000000
#     LEVELDB_TEST_DMA_MB    DMA测试文件大小（MiB），默认256
set -u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
BIN_DIR="${SCRIPT_DIR}/bin"
DATA_DIR="${SCRIPT_DIR}/data"
GPU_BUILD_DIR="${ROOT_DIR}/build-gpu"
CPU_BUILD_DIR="${ROOT_DIR}/build-cpu"

MODE="all"
DO_BUILD=0
for arg in "$@"; do
    case "${arg}" in
        --build) DO_BUILD=1 ;;
        all|correctness|perf|data|eval|write-pref|ycsb) MODE="${arg}" ;;
        write-perf) MODE="write-pref" ;;
        *)
            echo "参数无效：${arg}" >&2
            exit 2
            ;;
    esac
done

PASS_CNT=0
FAIL_CNT=0

DMA_MB=${LEVELDB_TEST_DMA_MB:-256}
PERF_RECORDS=${LEVELDB_TEST_RECORDS:-10000000}
DB_DIR="${DATA_DIR}/db"
DMA_FILE="${DATA_DIR}/dma.bin"

# 打印用例结果并累计计数。
pass() {
    echo "[PASS] $1"
    PASS_CNT=$((PASS_CNT + 1))
}

fail() {
    echo "[FAIL] $1"
    FAIL_CNT=$((FAIL_CNT + 1))
}

# 检查可执行文件是否存在。
require_bin() {
    if [ ! -x "${BIN_DIR}/$1" ]; then
        echo "缺少可执行文件 ${BIN_DIR}/$1，请先执行 ./test/run_tests.sh --build" >&2
        exit 1
    fi
}

# 编译GPU目标。
build_gpu() {
    echo "== 编译 =="
    cmake -S "${ROOT_DIR}" -B "${GPU_BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_STANDARD=17 \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DLEVELDB_BUILD_TESTS=OFF \
        -DLEVELDB_BUILD_BENCHMARKS=ON \
        -DLEVELDB_INSTALL=OFF >"${DATA_DIR}/cmake.log"
    if ! ninja -C "${GPU_BUILD_DIR}" dma_bench merge_bench sst_decode gpu_compact \
        gpu_compat preencode_check db_bench ycsb_bench; then
        echo "编译失败，日志见 ${GPU_BUILD_DIR}" >&2
        exit 1
    fi
}

# 生成DMA测试文件。
ensure_dma_file() {
    if [ -f "${DMA_FILE}" ] && [ "$(stat -c %s "${DMA_FILE}")" -eq $((DMA_MB * 1024 * 1024)) ]; then
        return 0
    fi
    echo "生成DMA测试文件 ${DMA_FILE}（${DMA_MB} MiB）"
    "${BIN_DIR}/dma_bench" --file="${DMA_FILE}" --size_mb="${DMA_MB}" --backend=none --chunk_kb=1024 >/dev/null
}

# 生成LevelDB数据集，供SST相关测试使用。
generate_db() {
    rm -rf "${DB_DIR}"
    if [ ! -x "${CPU_BUILD_DIR}/db_bench" ]; then
        echo "未找到 ${CPU_BUILD_DIR}/db_bench，跳过数据集生成" >&2
        return 1
    fi
    echo "生成LevelDB数据集 ${DB_DIR}"
    "${CPU_BUILD_DIR}/db_bench" \
        --benchmarks=fillrandom \
        --num=2000000 \
        --value_size=100 \
        --compression=0 \
        --max_file_size=8388608 \
        --write_buffer_size=33554432 \
        --db="${DB_DIR}" >"${DATA_DIR}/db_bench.log" 2>&1
    return $?
}

# 列出数据集内最大的k个SST文件（逗号分隔，仅文件名）。
largest_sst() {
    ls -S "${DB_DIR}"/*.ldb 2>/dev/null | head -n "$1" | xargs -r -n1 basename | paste -sd, -
}

# 正确性用例：DMA三个后端的数据一致性。
check_dma() {
    local backend=$1
    local out
    out=$("${BIN_DIR}/dma_bench" --file="${DMA_FILE}" --backend="${backend}" \
        --size_mb="${DMA_MB}" --chunk_kb=1024 --depth=4 2>&1)
    if echo "${out}" | grep -q "ok$"; then
        pass "DMA数据一致性（${backend}，1024 KiB块）"
    else
        fail "DMA数据一致性（${backend}）"
        echo "${out}" | tail -n 3
    fi
}

# 正确性用例：GPU解码结果与LevelDB迭代器逐记录一致。
check_sst_decode() {
    local files=0
    local ok=0
    while read -r f; do
        [ -z "${f}" ] && continue
        files=$((files + 1))
        if "${BIN_DIR}/sst_decode" --file="${DB_DIR}/${f}" 2>/dev/null | grep -q "^MATCH$"; then
            ok=$((ok + 1))
        fi
    done < <(ls -S "${DB_DIR}"/*.ldb 2>/dev/null | head -n 3 | xargs -r -n1 basename)
    if [ "${files}" -gt 0 ] && [ "${files}" -eq "${ok}" ]; then
        pass "GPU解码与迭代器一致（${ok}个SST文件）"
    else
        fail "GPU解码与迭代器一致（${ok}/${files}）"
    fi
}

# 正确性用例：GPU合并输出与CPU TableBuilder输出逐字节一致。
check_merge() {
    local k=$1
    local files
    files=$(largest_sst "${k}")
    if [ -z "${files}" ]; then
        fail "GPU合并逐字节一致（k=${k}，缺少数据集）"
        return
    fi
    local out
    out=$("${BIN_DIR}/gpu_compact" --db="${DB_DIR}" --files="${files}" --pivots=1024 \
        --gpu_encode --out_gpu="${DATA_DIR}/gpu_${k}.ldb" \
        --out_cpu="${DATA_DIR}/cpu_${k}.ldb" 2>&1)
    if echo "${out}" | grep -q "^IDENTICAL$"; then
        pass "GPU合并与设备端编码逐字节一致（k=${k}）"
    else
        fail "GPU合并与设备端编码逐字节一致（k=${k}）"
        echo "${out}" | tail -n 3
    fi
    rm -f "${DATA_DIR}/gpu_${k}.ldb" "${DATA_DIR}/cpu_${k}.ldb"
}

# 正确性用例：LevelDB自带单元测试。
check_unit_tests() {
    if [ ! -x "${CPU_BUILD_DIR}/leveldb_tests" ]; then
        echo "[SKIP] LevelDB单元测试（未找到 ${CPU_BUILD_DIR}/leveldb_tests）"
        return
    fi
    local out
    if ! out=$("${CPU_BUILD_DIR}/leveldb_tests" 2>&1); then
        fail "LevelDB单元测试（退出码非零）"
        echo "${out}" | tail -n 5
        return
    fi
    if echo "${out}" | grep -q "\[  PASSED  \]" && ! echo "${out}" | grep -q "\[  FAILED  \]"; then
        pass "LevelDB单元测试（$(echo "${out}" | grep -o '\[  PASSED  \] [0-9]* tests' | head -n1)）"
    else
        fail "LevelDB单元测试"
        echo "${out}" | tail -n 5
    fi
}

check_preencoded() {
    local file
    file=$(ls -S "${DB_DIR}"/*.ldb 2>/dev/null | head -n 1)
    if [ -z "${file}" ]; then
        fail "预编码块接口逐字节一致（缺少数据集）"
        return
    fi
    local out
    out=$("${BIN_DIR}/preencode_check" --file="${file}" 2>&1)
    if echo "${out}" | grep -q "^IDENTICAL$"; then
        pass "预编码块接口逐字节一致（$(basename "${file}")）"
    else
        fail "预编码块接口逐字节一致（$(basename "${file}")）"
        echo "${out}" | tail -n 3
    fi
}

# 正确性用例：同一数据库分别经CPU与GPU后端全量合并后内容一致。
# 同库加 Bloom 过滤器对比，覆盖设备端过滤器块路径。
check_gpu_bloom() {
    local cpu_copy="${DATA_DIR}/bloom_cpu"
    local gpu_copy="${DATA_DIR}/bloom_gpu"
    rm -rf "${cpu_copy}" "${gpu_copy}"
    cp -r "${DB_DIR}" "${cpu_copy}"
    cp -r "${DB_DIR}" "${gpu_copy}"
    local out
    out=$("${BIN_DIR}/gpu_compat" --db_cpu="${cpu_copy}" --db_gpu="${gpu_copy}" --bloom_bits=10 2>&1)
    if echo "${out}" | grep -q "^IDENTICAL$"; then
        pass "CPU与GPU后端合并结果一致（Bloom过滤器）"
    else
        fail "CPU与GPU后端合并结果一致（Bloom过滤器）"
        echo "${out}" | tail -n 5
    fi
    rm -rf "${cpu_copy}" "${gpu_copy}"
}

check_gpu_compat() {
    local cpu_copy="${DATA_DIR}/compat_cpu"
    local gpu_copy="${DATA_DIR}/compat_gpu"
    rm -rf "${cpu_copy}" "${gpu_copy}"
    cp -r "${DB_DIR}" "${cpu_copy}"
    cp -r "${DB_DIR}" "${gpu_copy}"
    local out
    out=$("${BIN_DIR}/gpu_compat" --db_cpu="${cpu_copy}" --db_gpu="${gpu_copy}" 2>&1)
    if echo "${out}" | grep -q "^IDENTICAL$"; then
        pass "CPU与GPU后端合并结果一致（$(echo "${out}" | grep -o 'GPU后端生成的表数量：[0-9]*' | grep -o '[0-9]*')张SST）"
    else
        fail "CPU与GPU后端合并结果一致"
        echo "${out}" | tail -n 5
    fi
    rm -rf "${cpu_copy}" "${gpu_copy}"
}

run_correctness() {
    echo "== 正确性测试 =="
    require_bin dma_bench
    require_bin sst_decode
    require_bin gpu_compact
    require_bin preencode_check
    require_bin gpu_compat
    ensure_dma_file
    if [ ! -d "${DB_DIR}" ] || [ -z "$(ls -A "${DB_DIR}"/*.ldb 2>/dev/null)" ]; then
        generate_db || echo "数据集缺失，SST相关用例将失败" >&2
    fi
    check_dma pinned
    check_dma hostmap
    check_sst_decode
    check_merge 4
    check_merge 8
    check_preencoded
    check_gpu_compat
    check_gpu_bloom
    check_unit_tests
}

# 性能用例：DMA各后端在多种块大小下的吞吐。
perf_dma() {
    echo
    "${BIN_DIR}/dma_bench" --file="${DMA_FILE}" --backend=all --size_mb="${DMA_MB}" \
        --chunk_kb=sweep --depth=4
}

# 性能用例：rank、partition两种合并算法与CPU归并的比较。
perf_merge() {
    echo
    "${BIN_DIR}/merge_bench" --records="${PERF_RECORDS}" --runs=8 --buckets=1024
}

# 性能用例：真实SST合并与设备端编码的时间分解。
perf_compact() {
    local k
    for k in 4 8 12; do
        local files
        files=$(largest_sst "${k}")
        [ -z "${files}" ] && continue
        echo
        "${BIN_DIR}/gpu_compact" --db="${DB_DIR}" --files="${files}" --pivots=1024 \
            --gpu_encode --out_gpu="${DATA_DIR}/perf_${k}.ldb" \
            --out_cpu="${DATA_DIR}/perf_cpu_${k}.ldb"
        rm -f "${DATA_DIR}/perf_${k}.ldb" "${DATA_DIR}/perf_cpu_${k}.ldb"
    done
}

# 性能用例：LevelDB自身compaction基线。
perf_db_bench() {
    if [ ! -x "${CPU_BUILD_DIR}/db_bench" ]; then
        echo "[SKIP] db_bench基线（未找到 ${CPU_BUILD_DIR}/db_bench）"
        return
    fi
    echo
    echo
    echo "== LevelDB基线（未启用GPU路径） =="
    "${CPU_BUILD_DIR}/db_bench" --benchmarks=fillrandom,compact --num=2000000 \
        --value_size=100 --compression=0 --db="${DATA_DIR}/benchdb" 2>&1 \
        | tr '\r' '\n' \
        | grep -E "^(fillrandom|compact|WARNING|Entries|RawSize)" 
    rm -rf "${DATA_DIR}/benchdb"
}

# 调用评测矩阵，which取db、ycsb或all。
run_eval() {
    local which=$1
    if ! command -v python3 >/dev/null 2>&1; then
        fail "评测矩阵（未找到python3）"
        return 1
    fi
    if [ ! -x "${GPU_BUILD_DIR}/db_bench" ]; then
        echo "缺少 ${GPU_BUILD_DIR}/db_bench，请先执行 ./test/run_tests.sh --build" >&2
        exit 1
    fi
    if [ "${which}" != "db" ]; then
        require_bin ycsb_bench
    fi
    echo
    echo "== 评测矩阵：${which} =="
    python3 "${SCRIPT_DIR}/eval_matrix.py" "${which}"
    local rc=$?
    if [ "${rc}" -ne 0 ]; then
        fail "评测矩阵：${which}"
        return "${rc}"
    fi
    pass "评测矩阵：${which}"
    return 0
}

run_perf() {
    echo "== 性能测试 =="
    require_bin dma_bench
    require_bin merge_bench
    ensure_dma_file
    perf_dma
    perf_merge
    if [ -d "${DB_DIR}" ]; then
        perf_compact
    fi
    perf_db_bench
}

mkdir -p "${DATA_DIR}" "${BIN_DIR}"

if [ "${DO_BUILD}" -eq 1 ]; then
    build_gpu
fi

case "${MODE}" in
    eval)
        run_eval all
        ;;
    write-pref)
        run_eval db
        ;;
    ycsb)
        run_eval ycsb
        ;;
    data)
        generate_db
        ensure_dma_file
        ;;
    correctness)
        run_correctness
        ;;
    perf)
        run_perf
        ;;
    all)
        run_correctness
        run_perf
        run_eval all
        ;;
esac

if [ "${MODE}" = "correctness" ] || [ "${MODE}" = "all" ] || \
   [ "${MODE}" = "write-pref" ] || [ "${MODE}" = "ycsb" ] || \
   [ "${MODE}" = "eval" ]; then
    echo "== 汇总：通过 ${PASS_CNT} 项，失败 ${FAIL_CNT} 项 =="
    [ "${FAIL_CNT}" -eq 0 ] || exit 1
fi
