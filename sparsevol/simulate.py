"""崩溃/竞争场景模拟驱动。

场景：
  1. data-flushed-mapping-lost   数据落盘、映射没落盘的进程退出 -> 写丢失但卷一致、无泄漏
  2. journal-committed           日志已提交、映射未检查点 -> 恢复重放后写在场
  3. confirmed-vs-unconfirmed    已确认 vs 未确认写 -> 恢复后逐块核对不同结果
  4. discard-vs-write-race       大段后台丢弃期间写入新数据 -> 新数据不被擦掉
  5. reads-near-discard          丢弃边界附近的并发读 -> 每块要么旧数据要么零，绝不撕裂
  6. process-exit                真实子进程退出（os._exit）后父进程恢复验证
"""

import os
import subprocess
import sys
import tempfile
import threading
import time

from .volume import SparseVolume
from .model import Model, make_block, classify_block, verify_blocks, ZERO_BLOCK
from .crash_worker import BLOCKS_PER_W


def _mktemp(tmp, name):
    return os.path.join(tmp, name + ".vol")


# ---------------------------------------------------------------- 场景 1

def scenario_data_flushed_mapping_lost(tmp):
    """数据先写、映射没落盘的进程退出：写丢失，卷一致，槽位无泄漏。"""
    path = _mktemp(tmp, "s1")
    vol = SparseVolume.create(path, num_lbas=256, journal_records=512)
    vol.write(10, [make_block(0xA000 + i) for i in range(4)])
    vol.debug_flush_device()          # 数据块已落盘
    vol.crash()                       # 但日志/映射没落盘，进程退出
    vol2 = SparseVolume.open(path)    # 恢复
    model = Model(256)                # 没有任何确认：全部应为零
    report = verify_blocks(vol2.read_one, model)
    stats = vol2.allocator_stats()
    leak = stats["free"] + stats["pending"] != 256
    vol2.close()
    ok = report.ok and not leak
    detail = report.summary() + f"\nallocator={stats} leak={leak}"
    return ok, detail


# ---------------------------------------------------------------- 场景 2

def scenario_journal_committed(tmp):
    """日志已提交（barrier）、映射未检查点：恢复重放后写在场。"""
    path = _mktemp(tmp, "s2")
    vol = SparseVolume.create(path, num_lbas=256, journal_records=512)
    tags = [0xB000 + i for i in range(6)]
    vol.write(20, [make_block(t) for t in tags])
    vol.barrier()                     # 日志提交记录落盘
    vol.crash()                       # 映射检查点没落盘，进程退出
    vol2 = SparseVolume.open(path)
    model = Model(256)
    model.write(20, tags)
    model.confirm()
    report = verify_blocks(vol2.read_one, model)
    vol2.close()
    return report.ok, report.summary()


# ---------------------------------------------------------------- 场景 3

def scenario_confirmed_vs_unconfirmed(tmp):
    """已确认写必须在场；未确认写可丢可留，但绝不出现意外值或撕裂。"""
    path = _mktemp(tmp, "s3")
    vol = SparseVolume.create(path, num_lbas=256, journal_records=512)
    model = Model(256)
    a = [0xC000 + i for i in range(64)]
    vol.write(0, [make_block(t) for t in a])
    model.write(0, a)
    vol.barrier()                     # A 已确认
    model.confirm()
    b = [0xC100 + i for i in range(64)]
    vol.write(64, [make_block(t) for t in b])   # B 未确认
    model.write(64, b)
    c = [0xC200 + i for i in range(16)]
    vol.write(32, [make_block(t) for t in c])   # C 未确认，覆盖已确认的 A 的一段
    model.write(32, c)
    vol.crash()
    vol2 = SparseVolume.open(path)
    report = verify_blocks(vol2.read_one, model)
    vol2.close()
    return report.ok, report.summary()


# ---------------------------------------------------------------- 场景 4

def scenario_discard_vs_write_race(tmp):
    """大段丢弃分段处理期间写入的新数据，不能被后台丢弃擦掉。"""
    path = _mktemp(tmp, "s4")
    N = 512
    vol = SparseVolume.create(path, num_lbas=N, journal_records=1024)
    model = Model(N)
    old = [0xD000] * N
    vol.write(0, [make_block(t) for t in old])
    model.write(0, old)
    vol.barrier()
    model.confirm()
    # 同步模式的大段丢弃：逐段推进，制造与新写的交错
    job = vol.discard(0, N, strategy="segmented", background=False)
    model.discard(0, N)
    for _ in range(4):                # 先处理 4 段（块 0..255）
        job.step()
    # 新数据落在【已处理区】和【未处理区】都不能被擦掉
    new_a = [0xD900 + i for i in range(4)]
    vol.write(4, [make_block(t) for t in new_a])      # 已处理区
    model.write(4, new_a)
    new_b = [0xDA00 + i for i in range(8)]
    vol.write(300, [make_block(t) for t in new_b])    # 未处理区
    model.write(300, new_b)
    job.run_to_completion()
    vol.barrier()
    model.confirm()
    vol.crash()
    vol2 = SparseVolume.open(path)
    report = verify_blocks(vol2.read_one, model)
    vol2.close()
    return report.ok, report.summary()


# ---------------------------------------------------------------- 场景 5

def scenario_reads_near_discard(tmp):
    """丢弃边界附近的未完成读：每块要么旧数据要么零，绝不撕裂、绝不异常。"""
    path = _mktemp(tmp, "s5")
    N = 256
    vol = SparseVolume.create(path, num_lbas=N, journal_records=1024)
    tag = 0xE000
    vol.write(0, [make_block(tag)] * N)
    vol.barrier()
    errors = []
    seen = {"old": 0, "zero": 0}

    def reader():
        try:
            for _ in range(400):
                for blk in vol.read(96, 64):   # 跨越段边界 128
                    kind, t = classify_block(blk)
                    if kind == "corrupt":
                        errors.append("torn block")
                        return
                    if kind == "pattern" and t != tag:
                        errors.append(f"foreign tag {t}")
                        return
                    seen["old" if kind == "pattern" else "zero"] += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    readers = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
    for r in readers:
        r.start()
    try:
        job = vol.discard(64, 128, strategy="segmented", background=True, seg_delay=0.001)
        job.wait()
    finally:
        for r in readers:
            r.join(timeout=5)
    vol.close()
    ok = not errors and seen["old"] > 0 and seen["zero"] > 0
    return ok, f"errors={errors[:3]} seen={seen}"


# ---------------------------------------------------------------- 场景 6

def scenario_process_exit(tmp):
    """真实子进程退出：脚本化执行后 os._exit，父进程恢复并逐块核对。"""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cases = {
        "WFX":   "数据落盘、映射没落盘 -> 写丢失",
        "WBX":   "barrier 后退出 -> 写在场",
        "WBWX":  "第一次确认、第二次未确认 -> 一在场二可丢",
        "WFWBX": "数据先落盘再 barrier -> 两个写都在场",
    }
    details = []
    all_ok = True
    for script, desc in cases.items():
        path = _mktemp(tmp, f"s6-{script}")
        subprocess.run(
            [sys.executable, "-m", "sparsevol.crash_worker", path, script],
            cwd=repo_root, check=True,
        )
        # 父进程按脚本语义重建期望模型
        model = Model(256)
        lba = 0
        tag = 0x5000
        for ch in script:
            if ch == "W":
                model.write(lba, [tag + i for i in range(BLOCKS_PER_W)])
                lba += BLOCKS_PER_W
                tag += BLOCKS_PER_W
            elif ch in "BC":
                model.confirm()
        vol = SparseVolume.open(path)   # 恢复
        report = verify_blocks(vol.read_one, model)
        stats = vol.allocator_stats()
        leak = stats["free"] + stats["pending"] + stats["mapped"] != 256
        vol.close()
        ok = report.ok and not leak
        all_ok = all_ok and ok
        details.append(
            f"  [{script}] {desc}: {'OK' if ok else 'FAIL'} "
            f"({report.summary().splitlines()[0]}, leak={leak})"
        )
    return all_ok, "\n".join(details)


# ---------------------------------------------------------------- 驱动

SCENARIOS = [
    ("data-flushed-mapping-lost", scenario_data_flushed_mapping_lost),
    ("journal-committed", scenario_journal_committed),
    ("confirmed-vs-unconfirmed", scenario_confirmed_vs_unconfirmed),
    ("discard-vs-write-race", scenario_discard_vs_write_race),
    ("reads-near-discard", scenario_reads_near_discard),
    ("process-exit", scenario_process_exit),
]


def main():
    tmp = tempfile.mkdtemp(prefix="sparsevol-sim-")
    failed = 0
    for name, fn in SCENARIOS:
        ok, detail = fn(tmp)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        for line in detail.splitlines():
            print(f"      {line}")
        if not ok:
            failed += 1
    print(f"\n{len(SCENARIOS) - failed}/{len(SCENARIOS)} scenarios passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
