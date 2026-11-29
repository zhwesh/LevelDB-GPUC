#!/usr/bin/env python3
"""Runs the evaluation matrix for the GPU compaction backend.

Every configuration is measured on a freshly loaded database so both backends
start from the same state. The script appends one row at a time to
docs/eval.md, so an interrupted run keeps the rows it already produced.
"""

import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "test/bin")
DBBENCH = os.path.join(ROOT, "build-gpu/db_bench")
YCSB = os.path.join(BIN, "ycsb_bench")
WORK = os.path.join(ROOT, ".agent/eval")
OUT = os.path.join(ROOT, "docs/eval.md")

BACKENDS = [("cpu", 0), ("gpu", 1)]


def run(cmd, env=None, timeout=1800):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def fresh_db(path):
    shutil.rmtree(path, ignore_errors=True)


def load_db(path, num, value_size, ycsb=True):
    fresh_db(path)
    if ycsb:
        rc, out, err = run([YCSB, f"--db={path}", "--load", f"--num={num}",
                            f"--value_size={value_size}"])
    else:
        rc, out, err = run([DBBENCH, "--benchmarks=fillrandom", f"--num={num}",
                            f"--value_size={value_size}", "--compression=0",
                            "--max_file_size=33554432",
                            "--write_buffer_size=33554432", f"--db={path}"])
    if rc != 0:
        raise RuntimeError(f"load failed: {err[-500:]}")


def bench_compact(path, num, value_size, backend, force_gpu=False):
    # The compact phase must run in the same process as the load: a separate
    # process would find the tree already compacted and measure nothing.
    fresh_db(path)
    rc, out, err = run([DBBENCH, "--benchmarks=fillrandom,compact",
                        f"--num={num}", f"--value_size={value_size}",
                        "--compression=0", "--max_file_size=33554432",
                        "--write_buffer_size=33554432", f"--db={path}",
                        f"--compaction_backend={backend}"],
                       env={"LEVELDB_GPU_IGNORE_VALUE_LIMIT": "1"} if force_gpu else None)
    tables = gpu_tables(path)
    for line in out.splitlines():
        if line.startswith("compact"):
            m = re.search(r"([0-9.]+) micros/op", line)
            if m:
                return float(m.group(1)) / 1000.0, tables
    raise RuntimeError(f"compact parse failed: {out[-300:]} {err[-300:]}")


def bench_fillrandom(path, num, value_size, backend):
    fresh_db(path)
    rc, out, err = run([DBBENCH, "--benchmarks=fillrandom", f"--num={num}",
                        f"--value_size={value_size}", "--compression=0",
                        "--max_file_size=33554432",
                        "--write_buffer_size=33554432", f"--db={path}",
                        f"--compaction_backend={backend}"])
    for line in out.splitlines():
        if line.startswith("fillrandom"):
            m = re.search(r"([0-9.]+) micros/op;\s+([0-9.]+) MB/s", line)
            if m:
                return float(m.group(1)), float(m.group(2))
    raise RuntimeError(f"fillrandom parse failed: {out[-300:]} {err[-300:]}")


def gpu_tables(path):
    try:
        with open(os.path.join(path, "LOG"), errors="ignore") as f:
            return sum(1 for line in f if "(gpu)" in line)
    except OSError:
        return 0


def bench_ycsb(base, num, value_size, ops, threads, workload, backend,
               read=None, update=None, insert=None, scan=None):
    path = os.path.join(WORK, "y")
    fresh_db(path)
    shutil.copytree(base, path)
    cmd = [YCSB, f"--db={path}", f"--workload={workload}", f"--num={num}",
           f"--ops={ops}", f"--threads={threads}", f"--value_size={value_size}",
           "--write_buffer=8388608", f"--compaction_backend={backend}"]
    if read is not None:
        cmd += [f"--read={read}", f"--update={update}", f"--insert={insert}",
                f"--scan={scan}"]
    rc, out, err = run(cmd)
    tables = gpu_tables(path)
    shutil.rmtree(path, ignore_errors=True)
    for line in out.splitlines():
        if re.match(r"^[a-f] ", line) or line.startswith("ratio"):
            m = re.search(r"([0-9]+) ops\s+([0-9]+) ops/s\s+avg\s+([0-9.]+) us\s+"
                          r"p50\s+([0-9]+)\s+p99\s+([0-9]+)\s+max\s+([0-9]+)", line)
            if m:
                return (int(m.group(2)), float(m.group(3)), int(m.group(4)),
                        int(m.group(5)), int(m.group(6)), tables)
    raise RuntimeError(f"ycsb parse failed: {out[-300:]} {err[-300:]}")


def append(text):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        f.write(text)
        f.flush()
    for line in text.splitlines():
        if line.startswith("#"):
            print(line.lstrip("#").strip())
        else:
            print(line)
    sys.stdout.flush()


def _display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1
               for ch in str(text))


def _pad(text, width, right):
    gap = " " * max(0, width - _display_width(text))
    return gap + str(text) if right else str(text) + gap


def table(headers, rows, right=None):
    """Append a Markdown table and print an aligned plain-text table."""
    right = set(right or ())
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in row] for row in rows]
    widths = [max([_display_width(headers[i])] +
                  [_display_width(row[i]) for row in rows])
              for i in range(len(headers))]
    md = ["| " + " | ".join(headers) + " |",
          "|" + "|".join(["---"] * len(headers)) + "|"]
    md += ["| " + " | ".join(row) + " |" for row in rows]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        f.write("\n".join(md) + "\n")
        f.flush()
    print("  ".join(_pad(headers[i], widths[i], i in right)
                    for i in range(len(headers))))
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print("  ".join(_pad(row[i], widths[i], i in right)
                        for i in range(len(headers))))
    sys.stdout.flush()


def main():
    os.makedirs(WORK, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    append(f"\n## 运行记录 {time.strftime('%Y-%m-%d %H:%M')}\n\n")

    if which in ("all", "db"):
        for num, vs, label in [(2000000, 100, "2M x 100B"),
                               (500000, 1024, "500k x 1KB")]:
            append(f"\n### db_bench compaction（{label}）\n\n")
            # Interleaved rounds: the machine drifts by tens of percent between
            # minutes, so both backends must be sampled in the same window.
            vals = {"cpu": [], "gpu": []}
            tables = {"cpu": 0, "gpu": 0}
            for _ in range(3):
                for name, be in BACKENDS:
                    v, t = bench_compact(os.path.join(WORK, "d"), num, vs, be)
                    vals[name].append(v)
                    tables[name] = t
            rows = []
            for name, be in BACKENDS:
                r = sorted(vals[name])
                rows.append([name, ", ".join(f"{x:.1f}" for x in vals[name]),
                             f"{r[1]:.1f}", str(tables[name])])
            if vs >= 1024:
                forced = []
                forced_tables = 0
                for _ in range(3):
                    v, forced_tables = bench_compact(os.path.join(WORK, "d"), num, vs, 1,
                                                     force_gpu=True)
                    forced.append(v)
                rows.append(["gpu（强制设备路径）",
                             ", ".join(f"{x:.1f}" for x in forced),
                             f"{sorted(forced)[1]:.1f}", str(forced_tables)])
            table(["后端", "3 次 (ms)", "中位数 (ms)", "GPU 表数"], rows,
                  right={1, 2, 3})

            append(f"\n### db_bench 写入（{label}）\n\n")
            # 两轮均保留，取中位数（两轮均值）：写入受页缓存状态影响，
            # 与 compact 组一样在同窗口内交替采样两个后端。
            got = {"cpu": [], "gpu": []}
            for _ in range(2):
                for name, be in BACKENDS:
                    us, mb = bench_fillrandom(os.path.join(WORK, "d"), num, vs, be)
                    got[name].append((us, mb))
            rows = []
            for name, be in BACKENDS:
                us = (got[name][0][0] + got[name][1][0]) / 2.0
                mb = (got[name][0][1] + got[name][1][1]) / 2.0
                rows.append([name, f"{us:.3f}", f"{mb:.1f}"])
            table(["后端", "微秒/条", "MB/s"], rows, right={1, 2})

    if which in ("all", "ycsb"):
        for num, vs, ops, threads, label in [
                (2000000, 100, 1000000, 1, "2M x 100B, 单线程"),
                (2000000, 100, 800000, 8, "2M x 100B, 8 线程"),
                (500000, 1024, 600000, 8, "500k x 1KB, 8 线程")]:
            base = os.path.join(WORK, "base")
            fresh_db(base)
            load_db(base, num, vs)
            append(f"\n### YCSB core 负载（{label}）\n\n")
            rows = []
            for w in "abcdef":
                best = {"cpu": (0, 0, 0), "gpu": (0, 0, 0)}
                for _ in range(2):
                    for name, be in BACKENDS:
                        thr, avg, p50, p99, mx, tables = bench_ycsb(
                            base, num, vs, ops, threads, w, be)
                        if thr > best[name][0]:
                            best[name] = (thr, p99, tables)
                row = [best["cpu"], best["gpu"]]
                rows.append([w.upper(), f"{row[0][0]:,}", f"{row[1][0]:,}",
                             str(row[0][1]), str(row[1][1]), str(row[1][2])])
            table(["负载", "CPU ops/s", "GPU ops/s", "p99 CPU (us)",
                   "p99 GPU (us)", "GPU 生成表数"], rows, right={1, 2, 3, 4, 5})

            append(f"\n### 读写比扫描（{label}）\n\n")
            rows = []
            ratios = [(90, 10), (80, 20), (50, 50), (20, 80), (10, 90)]
            for r, w in ratios:
                best = {"cpu": (0, 0, 0), "gpu": (0, 0, 0)}
                for _ in range(2):
                    for name, be in BACKENDS:
                        thr, avg, p50, p99, mx, tables = bench_ycsb(
                            base, num, vs, ops, threads, "ratio", be,
                            read=r, update=w, insert=0, scan=0)
                        if thr > best[name][0]:
                            best[name] = (thr, p99, tables)
                row = [best["cpu"], best["gpu"]]
                rows.append([f"{r}:{w}", f"{row[0][0]:,}", f"{row[1][0]:,}",
                             str(row[0][1]), str(row[1][1])])
            table(["读:写", "CPU ops/s", "GPU ops/s", "CPU p99", "GPU p99"],
                  rows, right={1, 2, 3, 4})
            shutil.rmtree(base, ignore_errors=True)

    append(f"\n用时 {time.time() - t0:.0f} s。\n")
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
