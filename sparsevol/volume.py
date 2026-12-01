"""稀疏卷：本地块映射层。

语义要点
--------
- 空洞读零：未映射的 LBA 直接返回全零块，不占物理槽位。
- 逐块交付（pointwise）：读/写/丢弃都以块为粒度独立生效，
  跨块请求不提供整体原子性，但单个块永远不会撕裂。
- 明确的写屏障：barrier() 先落数据、再落日志提交记录（两次显式 flush），
  返回时此前全部写/丢弃即为"已确认"，崩溃后必须仍在。
- 恢复日志：所有映射变更先入 WAL；崩溃后重放已提交事务复原映射，
  未提交事务的数据块成为孤儿并被回收。
- 后台丢弃：大段 discard 由后台任务分段处理。每个映射项携带写序号 wseq，
  丢弃任务只清除序号比自己旧的项——丢弃期间新写入的数据不会被后台擦掉。
  丢弃的 UNMAP 记录在任务启动时一次性入日志（日志顺序 == 序号顺序），
  因此 barrier 之后即使后台处理未完，恢复也能把整个丢弃重演到底。
- 读阻塞对比：discard 支持 'whole'（整段加锁，持有全部段锁直到结束）
  与 'segmented'（分段加锁，处理一段放一段）两种策略。
"""

import os
import struct
import threading
import time

from .device import SimBlockDevice, BLOCK_SIZE
from .journal import (
    Journal, T_WRITE_MAP, T_UNMAP, T_COMMIT,
    pack_rec, unpack_rec, txn_crc,
)

HOLE = 0xFFFFFFFF
SEG_BLOCKS = 64  # 每段 64 块 = 256 KiB

_SB = struct.Struct("<8s10I")
_SB_MAGIC = b"SPVOL001"
_SB_VERSION = 1


class VolumeError(Exception):
    pass


class VolumeFull(VolumeError):
    pass


class VolumeClosed(VolumeError):
    pass


class LockStats:
    """读路径锁等待统计（基准测试用）。"""

    def __init__(self):
        self._lk = threading.Lock()
        self.count = 0
        self.total = 0.0
        self.max = 0.0

    def record(self, dt):
        with self._lk:
            self.count += 1
            self.total += dt
            if dt > self.max:
                self.max = dt

    def snapshot(self):
        with self._lk:
            return self.count, self.total, self.max


class _Allocator:
    """物理槽位分配器。被释放的槽位先入 pending，

    等对应的解除映射随 barrier/checkpoint 落盘后才可复用——
    否则崩溃重放可能出现两个 LBA 共用同一槽位。
    """

    def __init__(self, nslots, free=None):
        self._lock = threading.Lock()
        self.free = list(free) if free is not None else list(range(nslots))
        self.pending = []

    def alloc(self, n):
        with self._lock:
            if len(self.free) < n:
                raise VolumeFull(f"need {n} slots, only {len(self.free)} free")
            out = self.free[-n:]
            del self.free[-n:]
            return out

    def retire(self, slots):
        with self._lock:
            self.pending.extend(slots)

    def reclaim(self):
        with self._lock:
            self.free.extend(self.pending)
            self.pending.clear()

    def counts(self):
        with self._lock:
            return len(self.free), len(self.pending)


class DiscardJob:
    """一次大段丢弃任务。可后台线程执行，也可同步 step() 逐段推进（测试用）。"""

    def __init__(self, vol, start, count, strategy, seg_delay):
        self.vol = vol
        self.start = start
        self.count = count
        self.strategy = strategy
        self.seg_delay = seg_delay
        self.seq = None
        self.txn = None
        self.done = threading.Event()
        self.error = None
        self.segments_processed = 0
        self.background = False
        self._thread = None
        self._held_locks = None  # whole 策略：持有的全部段锁

    def segments(self):
        """按段边界切分 [(seg_idx, lba_lo, lba_hi), ...]"""
        out = []
        sb = self.vol.seg_blocks
        first, last = self.start, self.start + self.count
        seg = first // sb
        while seg * sb < last:
            lo = max(first, seg * sb)
            hi = min(last, (seg + 1) * sb)
            if lo < hi:
                out.append((seg, lo, hi))
            seg += 1
        return out

    # -- 同步推进 --

    def step(self):
        """处理一个段；全部完成返回 True。"""
        if self.done.is_set():
            return True
        vol = self.vol
        if not vol._alive:
            self.done.set()
            return True
        segs = self.segments()
        if self.strategy == "whole" and self._held_locks is None:
            # 整段锁定：一次性按序持有范围内全部段锁，直到任务结束
            locks = [vol._seg_locks[s] for s, _, _ in segs]
            for lk in locks:
                lk.acquire()
            self._held_locks = locks
        idx = self.segments_processed
        if idx >= len(segs):
            self._finish()
            return True
        seg_idx, lo, hi = segs[idx]
        if self.strategy == "whole":
            vol._apply_unmaps(lo, hi, self.seq, self.seg_delay)
        else:
            lk = vol._seg_locks[seg_idx]
            with lk:
                vol._apply_unmaps(lo, hi, self.seq, self.seg_delay)
        self.segments_processed += 1
        if self.segments_processed >= len(segs):
            self._finish()
        return self.done.is_set()

    def _finish(self):
        if self._held_locks:
            for lk in self._held_locks:
                lk.release()
            self._held_locks = None
        self.done.set()

    # -- 后台执行 --

    def launch(self):
        self.background = True
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"discard-{self.start}+{self.count}")
        self._thread.start()

    def _run(self):
        try:
            while not self.done.is_set() and self.vol._alive:
                self.step()
        except Exception as exc:  # noqa: BLE001 - 后台任务不炸主线程
            self.error = exc
            self._finish()

    def wait(self, timeout=None):
        ok = self.done.wait(timeout)
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return ok

    def run_to_completion(self):
        while not self.done.is_set():
            self.step()


class SparseVolume:
    """稀疏卷。布局：superblock | journal | mapping | data slots。"""

    # ---------- 创建 / 打开 / 恢复 ----------

    @classmethod
    def create(cls, path, num_lbas=4096, journal_records=2048,
               nslots=None, seg_blocks=SEG_BLOCKS):
        nslots = nslots if nslots is not None else num_lbas
        bs = BLOCK_SIZE
        journal_start = 1
        journal_blocks = 1 + (journal_records * 32 + bs - 1) // bs
        mapping_start = journal_start + journal_blocks
        mapping_blocks = (num_lbas * 4 + bs - 1) // bs
        data_start = mapping_start + mapping_blocks
        total = data_start + nslots
        dev = SimBlockDevice(path, total, bs, create=True)
        sb = _SB.pack(_SB_MAGIC, _SB_VERSION, bs, num_lbas, nslots, seg_blocks,
                      journal_start, journal_records, mapping_start, data_start, 0)
        dev.write_block(0, sb + b"\x00" * (bs - _SB.size))
        # 映射区初始化为全 HOLE（0xFF），不是零！
        for i in range(mapping_blocks):
            dev.write_block(mapping_start + i, b"\xff" * bs)
        jr = Journal(dev, journal_start, journal_records, bs)
        jr.epoch = 1
        jr.count = 0
        jr.stage_header()
        dev.flush()
        return cls(dev, num_lbas, nslots, seg_blocks,
                   journal_start, journal_records, mapping_start, data_start,
                   fresh=True)

    @classmethod
    def open(cls, path):
        """打开已有卷并执行崩溃恢复：重放已提交事务，回收孤儿槽位。"""
        bs = BLOCK_SIZE
        size = os.path.getsize(path)
        dev = SimBlockDevice(path, size // bs, bs, create=False)
        sb = dev.read_block(0)
        (magic, version, sbs, num_lbas, nslots, seg_blocks,
         journal_start, journal_records, mapping_start, data_start, _rsv) = \
            _SB.unpack(sb[:_SB.size])
        if magic != _SB_MAGIC or version != _SB_VERSION or sbs != bs:
            dev.close()
            raise VolumeError("bad superblock")
        vol = cls(dev, num_lbas, nslots, seg_blocks,
                  journal_start, journal_records, mapping_start, data_start,
                  fresh=False)
        vol._recover()
        return vol

    def __init__(self, dev, num_lbas, nslots, seg_blocks,
                 journal_start, journal_records, mapping_start, data_start,
                 fresh):
        self._dev = dev
        self.num_lbas = num_lbas
        self.nslots = nslots
        self.seg_blocks = seg_blocks
        self._mapping_start = mapping_start
        self._mapping_blocks = (num_lbas * 4 + BLOCK_SIZE - 1) // BLOCK_SIZE
        self._data_start = data_start
        self._journal = Journal(dev, journal_start, journal_records)
        self._slot = [HOLE] * num_lbas
        self._wseq = [0] * num_lbas
        nseg = (num_lbas + seg_blocks - 1) // seg_blocks
        self._seg_locks = [threading.Lock() for _ in range(nseg)]
        self._journal_lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._journal_lock)
        self._inflight = {}          # txn -> seq，已入日志缓冲但映射未更新的写
        self._pending = []           # 待落盘的日志记录（元组形式）
        self._seq = 0
        self._txn_ctr = 1
        self._alloc = _Allocator(nslots)
        self._alive = True
        self._jobs = []
        if fresh:
            self._dev.flush()

    def _recover(self):
        """映射区 + 日志重放 -> 一致状态；随后立即检查点固化。"""
        # 1) 读映射区（最近一次检查点的状态）
        raw = b"".join(self._dev.read_block(self._mapping_start + i)
                       for i in range(self._mapping_blocks))
        vals = struct.unpack(f"<{self.num_lbas}I", raw[: self.num_lbas * 4])
        self._slot = list(vals)
        self._wseq = [0] * self.num_lbas
        # 2) 重放日志中已提交的事务（按记录顺序 == 序号顺序）
        recs = self._journal.load_records()
        txns, commits, order = {}, {}, []
        for r in recs:
            rtype, txn, seq, lba, aux = r
            if rtype == T_COMMIT:
                commits[txn] = (seq, aux)  # seq 字段=txn_crc, aux=记录数
            else:
                txns.setdefault(txn, []).append(r)
                order.append(r)
        valid = set()
        for txn, rs in txns.items():
            c = commits.get(txn)
            if c is None or c[1] != len(rs):
                continue
            if txn_crc([pack_rec(*r) for r in rs]) == c[0]:
                valid.add(txn)
        max_seq = 0
        for rtype, txn, seq, lba, aux in order:
            if txn not in valid:
                continue
            if rtype == T_WRITE_MAP:
                self._slot[lba] = aux
                self._wseq[lba] = seq
                max_seq = max(max_seq, seq)
            elif rtype == T_UNMAP:
                for i in range(lba, lba + aux):
                    self._slot[i] = HOLE
                    self._wseq[i] = 0
        self._seq = max_seq  # 新序号必须超过所有现存 wseq
        # 3) 重建空闲槽位集合：未被映射引用的槽位全部回收（含孤儿数据块）
        used = {s for s in self._slot if s != HOLE}
        self._alloc = _Allocator(self.nslots,
                                 free=[s for s in range(self.nslots) if s not in used])
        # 4) 固化恢复结果（重放是幂等的，恢复中再崩溃也安全）
        self.checkpoint()

    # ---------- 基本约束 ----------

    def _check_alive(self):
        if not self._alive:
            raise VolumeClosed("volume has crashed or is closed")

    def _check_range(self, start, count):
        if start < 0 or count < 0 or start + count > self.num_lbas:
            raise ValueError(f"range [{start},{start}+{count}) out of {self.num_lbas}")

    def _next_txn(self):
        txn = (self._journal.epoch << 32) | self._txn_ctr
        self._txn_ctr += 1
        return txn

    # ---------- 读 ----------

    def read(self, start, count=1, stats=None):
        """逐块读。空洞返回全零块。stats 给定时记录每块的段锁等待时间。"""
        self._check_alive()
        self._check_range(start, count)
        out = []
        for i in range(count):
            lba = start + i
            lk = self._seg_locks[lba // self.seg_blocks]
            if stats is not None:
                t0 = time.perf_counter()
                lk.acquire()
                stats.record(time.perf_counter() - t0)
            else:
                lk.acquire()
            try:
                s = self._slot[lba]
                if s == HOLE:
                    out.append(b"\x00" * BLOCK_SIZE)
                else:
                    out.append(self._dev.read_block(self._data_start + s))
            finally:
                lk.release()
        return out

    def read_one(self, lba):
        return self.read(lba, 1)[0]

    # ---------- 写 ----------

    def write(self, start, blocks):
        """写一个事务（可跨多块）。返回时不保证持久；barrier() 之后才确认。"""
        self._check_alive()
        n = len(blocks)
        if n == 0:
            return
        self._check_range(start, n)
        for b in blocks:
            if len(b) != BLOCK_SIZE:
                raise ValueError("block must be exactly BLOCK_SIZE")
        # 日志将满时先检查点（回收 pending 槽位）
        if (self._journal.count + len(self._pending) + 2 * n + 8
                > self._journal.capacity):
            self.checkpoint()
        try:
            slots = self._alloc.alloc(n)
        except VolumeFull:
            self.checkpoint()  # 回收 pending 槽位后重试一次
            slots = self._alloc.alloc(n)
        # 1) 数据先写（此时仅易失；持久化顺序由 barrier/checkpoint 保证）
        for i, b in enumerate(blocks):
            self._dev.write_block(self._data_start + slots[i], b)
        # 2) 入日志缓冲并分配序号；标记在途
        with self._journal_lock:
            self._seq += 1
            seq = self._seq
            txn = self._next_txn()
            for i in range(n):
                self._pending.append((T_WRITE_MAP, txn, seq, start + i, slots[i]))
            self._inflight[txn] = seq
        # 3) 更新内存映射（按段加锁，段内连续）
        old = []
        i = 0
        while i < n:
            seg = (start + i) // self.seg_blocks
            with self._seg_locks[seg]:
                j = i
                while j < n and (start + j) // self.seg_blocks == seg:
                    lba = start + j
                    if self._slot[lba] != HOLE:
                        old.append(self._slot[lba])
                    self._slot[lba] = slots[j]
                    self._wseq[lba] = seq
                    j += 1
            i = j
        with self._journal_lock:
            del self._inflight[txn]
            self._inflight_cond.notify_all()
        # 被覆盖的旧槽位：等本次映射变更落盘后才可复用
        if old:
            self._alloc.retire(old)

    # ---------- 丢弃 ----------

    def discard(self, start, count, strategy="segmented",
                background=True, seg_delay=0.0):
        """丢弃一段空间。大段由后台任务分段处理。

        日志先行：UNMAP 记录在任务启动时一次性入日志缓冲，
        序号顺序与日志顺序一致——晚于本任务序号的写入（新数据）
        在内存中被 wseq 守卫跳过，在恢复时被重放顺序保护，都不会被擦掉。
        """
        self._check_alive()
        self._check_range(start, count)
        if count == 0:
            raise ValueError("empty discard")
        if strategy not in ("whole", "segmented"):
            raise ValueError("strategy must be 'whole' or 'segmented'")
        job = DiscardJob(self, start, count, strategy, seg_delay)
        with self._journal_lock:
            self._seq += 1
            job.seq = self._seq
            # 宽限期：等所有序号更旧的在途写完成映射更新，
            # 保证"序号 < job.seq 的写"对丢弃任务可见
            while any(s < job.seq for s in self._inflight.values()):
                self._inflight_cond.wait()
            job.txn = self._next_txn()
            for _seg, lo, hi in job.segments():
                self._pending.append((T_UNMAP, job.txn, job.seq, lo, hi - lo))
        self._jobs.append(job)
        if background:
            job.launch()
        return job

    def _apply_unmaps(self, lo, hi, job_seq, seg_delay):
        """清除 [lo,hi) 内序号更旧的映射。调用方须已持有对应段锁。"""
        freed = []
        for lba in range(lo, hi):
            s = self._slot[lba]
            if s != HOLE and self._wseq[lba] < job_seq:
                self._slot[lba] = HOLE
                self._wseq[lba] = 0
                freed.append(s)
        if freed:
            self._alloc.retire(freed)
        if seg_delay:
            time.sleep(seg_delay)  # 模拟该段的丢弃 I/O 耗时（持锁）

    # ---------- 屏障 / 检查点 ----------

    def barrier(self):
        """写屏障：返回时此前全部写/丢弃已确认（崩溃后仍在）。

        顺序：1) flush 设备——所有数据块落盘；
              2) 日志记录 + COMMIT 落盘——映射意图落盘。
        """
        self._check_alive()
        with self._journal_lock:
            self._dev.flush()  # 屏障 1：数据
            if self._pending:
                packed = self._pack_pending(self._pending)
                self._pending = []
                self._journal.stage_append(packed)
                self._dev.flush()  # 屏障 2：日志提交记录
            self._alloc.reclaim()

    @staticmethod
    def _pack_pending(recs):
        """按事务分组，各事务记录后附 COMMIT（含记录数与 CRC）。"""
        by_txn = {}
        for r in recs:
            by_txn.setdefault(r[1], []).append(r)
        out = []
        for txn, rs in by_txn.items():
            packed = [pack_rec(*r) for r in rs]
            out.extend(packed)
            out.append(pack_rec(T_COMMIT, txn, txn_crc(packed), 0, len(rs)))
        return out

    def checkpoint(self):
        """检查点：映射表落盘后复位日志。也把未确认操作一并持久化。"""
        self._check_alive()
        with self._journal_lock:
            self._dev.flush()  # 数据先于映射落盘
            # 等在途写完成映射更新，保证快照与其日志记录一致
            while self._inflight:
                self._inflight_cond.wait()
        # 等后台丢弃任务收尾（只持段锁，与 journal_lock 无环）
        for job in list(self._jobs):
            if job.background and not job.done.is_set():
                job.wait()
        with self._journal_lock:
            for lk in self._seg_locks:  # 一致快照
                lk.acquire()
            try:
                arr = struct.pack(f"<{self.num_lbas}I", *self._slot)
                for i in range(self._mapping_blocks):
                    chunk = arr[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE]
                    self._dev.write_block(
                        self._mapping_start + i,
                        chunk + b"\x00" * (BLOCK_SIZE - len(chunk)))
            finally:
                for lk in self._seg_locks:
                    lk.release()
            self._dev.flush()          # 映射落盘
            self._journal.stage_reset()
            self._dev.flush()          # 日志复位落盘
            # 未完成的同步丢弃任务记录保留，其余随快照固化而清除
            active = {j.txn for j in self._jobs if not j.done.is_set()}
            if active:
                self._pending = [r for r in self._pending if r[1] in active]
            else:
                self._pending.clear()
            self._alloc.reclaim()

    # ---------- 崩溃模拟 / 生命周期 ----------

    def crash(self):
        """模拟进程退出/掉电：未落盘的一切（含内存映射）全部丢失。"""
        self._alive = False
        self._dev.crash()

    def debug_flush_device(self):
        """测试钩子：只把设备覆盖层落盘（数据落盘，但日志/映射不动）。

        用于模拟"数据先写、映射没落盘"的进程退出。
        """
        self._dev.flush()

    def close(self):
        if not self._alive:
            return
        for job in list(self._jobs):
            if job.background and not job.done.is_set():
                job.wait()
        self.checkpoint()
        self._dev.close()
        self._alive = False

    # ---------- 状态查询 ----------

    def allocator_stats(self):
        free, pending = self._alloc.counts()
        return {"free": free, "pending": pending,
                "mapped": sum(1 for s in self._slot if s != HOLE)}

    def info(self):
        return {
            "num_lbas": self.num_lbas,
            "nslots": self.nslots,
            "seg_blocks": self.seg_blocks,
            "journal_epoch": self._journal.epoch,
            "journal_count": self._journal.count,
            "pending_records": len(self._pending),
            "device_flushes": self._dev.flushes,
        }
