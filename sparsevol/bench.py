"""读阻塞对比基准：整段锁定（whole） vs 分段更新（segmented）。

同一负载跑两遍：若干读线程在热点区间内不断随机读，
同时一个大段 discard 在后台处理同一区间。
度量读路径在段锁上的等待时间。
"""

import os
import random
import sys
import tempfile
import threading
import time

from .volume import SparseVolume, LockStats
from .model import make_block


def run_strategy(strategy, num_lbas=8192, hot=4096, nreaders=8,
                 seg_delay=0.002, warmup=0.05, think=0.0002, seed=1234):
    tmp = tempfile.mkdtemp(prefix="sparsevol-bench-")
    path = os.path.join(tmp, f"bench-{strategy}.vol")
    vol = SparseVolume.create(path, num_lbas=num_lbas,
                              journal_records=max(2048, num_lbas // 2))
    # 预写热点区并确认
    CHUNK = 256
    for base in range(0, hot, CHUNK):
        vol.write(base, [make_block(0xF000 + base + i) for i in range(CHUNK)])
    vol.barrier()

    stats = LockStats()
    stop = threading.Event()
    counters = [0] * nreaders

    def reader(tid):
        rng = random.Random(seed + tid)
        # 读一块、"用"一块（think time）：模拟真实读者而非纯自旋抢锁
        while not stop.is_set():
            vol.read(rng.randrange(hot), stats=stats)
            counters[tid] += 1
            time.sleep(think)

    readers = [threading.Thread(target=reader, args=(t,), daemon=True)
               for t in range(nreaders)]
    for r in readers:
        r.start()
    try:
        time.sleep(warmup)  # 预热，丢掉启动抖动
        # 重置统计，只测丢弃期间
        with stats._lk:
            stats.count = 0
            stats.total = 0.0
            stats.max = 0.0
        for t in range(nreaders):
            counters[t] = 0

        t0 = time.perf_counter()
        job = vol.discard(0, hot, strategy=strategy, background=True,
                          seg_delay=seg_delay)
        job.wait()
        job_ms = (time.perf_counter() - t0) * 1000
    finally:
        stop.set()
        for r in readers:
            r.join()

    n, total_wait, max_wait = stats.snapshot()
    reads = sum(counters)
    vol.close()
    return {
        "strategy": strategy,
        "job_ms": job_ms,
        "reads": reads,
        "total_wait_ms": total_wait * 1000,
        "mean_wait_ms": (total_wait / n * 1000) if n else 0.0,
        "max_wait_ms": max_wait * 1000,
        "blocked_pct": (total_wait / (nreaders * job_ms / 1000) * 100)
                       if job_ms else 0.0,
    }


def main():
    print("sparsevol 读阻塞对比：整段锁定 vs 分段更新")
    print("负载：8 个读线程在 4096 块热点区随机读（每块 0.2ms 处理时间）；")
    print("      后台 discard 同一区间（64 段 × 2ms/段）\n")
    results = [run_strategy(s) for s in ("whole", "segmented")]
    hdr = (f"{'strategy':<11} {'job_ms':>9} {'reads':>7} {'total_wait_ms':>14} "
           f"{'mean_wait_ms':>13} {'max_wait_ms':>12} {'blocked%':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['strategy']:<11} {r['job_ms']:>9.1f} {r['reads']:>7} "
              f"{r['total_wait_ms']:>14.1f} {r['mean_wait_ms']:>13.3f} "
              f"{r['max_wait_ms']:>12.1f} {r['blocked_pct']:>8.1f}%")
    w, s = results
    print(f"\n结论：")
    print(f"  最大单次读阻塞：整段 {w['max_wait_ms']:.1f}ms（≈整个任务时长）"
          f" vs 分段 {s['max_wait_ms']:.1f}ms（≈一段的处理时间）")
    print(f"  丢弃期间读吞吐：整段 {w['reads']} 次 vs 分段 {s['reads']} 次")
    print(f"  读阻塞总时长：  整段 {w['total_wait_ms']:.0f}ms vs 分段 {s['total_wait_ms']:.0f}ms")


if __name__ == "__main__":
    main()
