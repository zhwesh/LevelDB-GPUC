#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Derivation and validation of the job-level CPU/GPU cost model.

The model predicts the wall time of one compaction from two features:
total input bytes and estimated record count (units: ms, MB, records):

    T_cpu  = kCpuFixedMs + kCpuUsPerRecord * records / 1000 + kCpuMsPerMB * MB
    T_gpu  = (kGpuFixedMs + kGpuUsPerRecord * records / 1000 + kGpuMsPerMB * MB)
             * gpu_ema

Constant derivation: least-squares fit (ms = a + b * records/1000 + c * MB)
over the 2026-11-29 measurement campaign in /tmp/model_measure/ (three
corpora, 100 B x 2M / 256 B x 1M / 1 KB x 500k, one backend per run):
99 CPU jobs and 108 GPU jobs logged by db_impl.cc, with corpus-true record
counts (CPU records derived as bytes / value-key size).

    cpu fit:  a = 27.10 ms   b = 0.0151 ms/k   c = 1.833 ms/MB
    gpu fit:  a = 11.78 ms   b = -0.0522 ms/k  c = 1.043 ms/MB

Both backends are dominated by the byte term; the per-record slopes are
near zero. The negative gpu per-record slope is a collinearity artifact
(records and MB are perfectly correlated inside each corpus), so the
constant is clamped to 0.01 ms/k. Accuracy of the fitted constants:

    cpu: MAPE 24.7%, median error 17.3% (per corpus: 14.4/16.5/24.0%)
    gpu: MAPE 11.1%, median error  8.3% (per corpus:  8.4/15.0/ 7.4%)

The prediction ranks the two backends for the same job; it is not an
absolute latency forecast. gpu_ema (online correction) tracks drift.

Usage: python3 test/cost_model.py
"""

K_CPU_FIXED = 27.1
K_CPU_US_REC = 0.015
K_CPU_MS_MB = 1.83
K_GPU_FIXED = 11.8
K_GPU_US_REC = 0.01
K_GPU_MS_MB = 1.04

# (MB, records, cpu_ms, gpu_ms, note) -- aggregate compact phases (sums of
# per-job times across the whole database); the model predicts per-job time,
# so these rows only check the direction of the backend ranking.
VALID = [
    (200.0, 2_000_000, 810.8, 331.7, "sec44 2M compact, 8 MiB output, locked"),
    (500.0, 5_000_000, 3953.6, 1080.8, "sec44 5M compact, 64 MiB output, locked"),
    (200.0, 2_000_000, 665.1, 305.5, "P3 2M compact, 32 MiB output"),
    (500.0, 500_000, 1668.4, 1507.5, "sec49 500k x 1KB compact (default)"),
]

# workload-level totals: include memtable writes, so only the ranking matters.
RANK = [
    (200.0, 2_000_000, 4834.0, 2766.0, "sec44 2M fillrandom total"),
    (500.0, 5_000_000, 18080.0, 7770.0, "sec44 5M fillrandom total"),
    (500.0, 500_000, 11195.0, 3806.5, "sec49 500k x 1KB fillrandom total"),
]


def cpu_ms(mb, rec):
    return K_CPU_FIXED + K_CPU_US_REC * rec / 1000.0 + K_CPU_MS_MB * mb


def gpu_ms(mb, rec):
    return K_GPU_FIXED + K_GPU_US_REC * rec / 1000.0 + K_GPU_MS_MB * mb


print("T_cpu(ms) = %.1f + %.3f * records(1e6) + %.3f * MB" % (K_CPU_FIXED, K_CPU_US_REC * 1000, K_CPU_MS_MB))
print("T_gpu(ms) = %.1f + %.3f * records(1e6) + %.3f * MB" % (K_GPU_FIXED, K_GPU_US_REC * 1000, K_GPU_MS_MB))
print()
print("primary validation (full compactions):")
for mb, rec, c, g, note in VALID:
    pc, pg = cpu_ms(mb, rec), gpu_ms(mb, rec)
    print("  %-44s cpu %7.1f vs %7.1f (%+5.1f%%) | gpu %7.1f vs %7.1f (%+5.1f%%) | ratio %.2f vs %.2f"
          % (note, pc, c, (pc - c) / c * 100, pg, g, (pg - g) / g * 100,
             c / g, pc / pg if pg else 0))
print()
print("ranking checks (workload totals, ranking only):")
for mb, rec, c, g, note in RANK:
    pc, pg = cpu_ms(mb, rec), gpu_ms(mb, rec)
    print("  %-40s cpu %7.1f vs %7.1f | gpu %7.1f vs %7.1f | pick %s (actual %s)"
          % (note, pc, c, pg, g, "GPU" if pg < pc else "CPU", "GPU" if g < c else "CPU"))
print()
print("decision sweep (100B values, records = MB * 8.065k):")
for mb in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
    rec = mb * 8065
    pc, pg = cpu_ms(mb, rec), gpu_ms(mb, rec)
    print("  %5.0f MB  cpu %8.1f ms  gpu %8.1f ms  -> %s" % (mb, pc, pg, "GPU" if pg < pc else "CPU"))
print()
print("value-size sensitivity at 64 MB input:")
for kb, rec in ((0.1, 516_129), (1.0, 62_015), (4.0, 15_625)):
    pc, pg = cpu_ms(64, rec), gpu_ms(64, rec)
    print("  value %5.1f KB  cpu %7.1f ms  gpu %7.1f ms  -> %s" % (kb, pc, pg, "GPU" if pg < pc else "CPU"))
