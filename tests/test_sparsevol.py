"""sparsevol 单元测试。"""

import os
import random
import struct
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sparsevol.device import SimBlockDevice, BLOCK_SIZE
from sparsevol.journal import Journal, pack_rec, T_WRITE_MAP, T_COMMIT
from sparsevol.model import (
    Model, make_block, classify_block, verify_blocks, ZERO_BLOCK,
)
from sparsevol.volume import SparseVolume, LockStats, VolumeClosed


class TempVolMixin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sparsevol-test-")
        self.path = os.path.join(self.tmp, "t.vol")

    def create(self, num_lbas=256, journal_records=512, **kw):
        return SparseVolume.create(self.path, num_lbas=num_lbas,
                                   journal_records=journal_records, **kw)


class TestBasic(TempVolMixin):
    def test_hole_reads_zero(self):
        vol = self.create()
        for blk in vol.read(0, 256):
            self.assertEqual(blk, ZERO_BLOCK)
        vol.close()

    def test_write_read_roundtrip(self):
        vol = self.create()
        data = [make_block(1), make_block(2), make_block(3)]
        vol.write(100, data)
        self.assertEqual(vol.read(100, 3), data)
        self.assertEqual(vol.read_one(99), ZERO_BLOCK)   # 邻近仍是空洞
        self.assertEqual(vol.read_one(103), ZERO_BLOCK)
        vol.close()

    def test_overwrite(self):
        vol = self.create()
        vol.write(5, [make_block(1)])
        vol.write(5, [make_block(2)])
        self.assertEqual(vol.read_one(5), make_block(2))
        vol.close()

    def test_ops_after_crash_raise(self):
        vol = self.create()
        vol.crash()
        with self.assertRaises(VolumeClosed):
            vol.read_one(0)
        with self.assertRaises(VolumeClosed):
            vol.write(0, [make_block(1)])


class TestBarrierAndRecovery(TempVolMixin):
    def test_unconfirmed_write_lost_on_crash(self):
        vol = self.create()
        vol.write(0, [make_block(1)])
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        self.assertEqual(vol2.read_one(0), ZERO_BLOCK)
        vol2.close()

    def test_confirmed_write_survives_crash(self):
        vol = self.create()
        vol.write(0, [make_block(42)])
        vol.barrier()
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        self.assertEqual(vol2.read_one(0), make_block(42))
        vol2.close()

    def test_data_flushed_but_mapping_not(self):
        """数据落盘、映射没落盘：写丢失，卷一致，槽位回收。"""
        vol = self.create()
        vol.write(10, [make_block(7)] * 4)
        vol.debug_flush_device()
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        self.assertEqual(vol2.read(10, 4), [ZERO_BLOCK] * 4)
        stats = vol2.allocator_stats()
        self.assertEqual(stats["free"] + stats["pending"], 256)
        vol2.close()

    def test_checkpoint_persists_without_barrier(self):
        vol = self.create()
        vol.write(0, [make_block(9)])
        vol.checkpoint()
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        self.assertEqual(vol2.read_one(0), make_block(9))
        vol2.close()

    def test_recovery_idempotent(self):
        vol = self.create()
        vol.write(0, [make_block(11)] * 8)
        vol.barrier()
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        vol2.crash()          # 恢复后再次崩溃
        vol3 = SparseVolume.open(self.path)
        self.assertEqual(vol3.read(0, 8), [make_block(11)] * 8)
        vol3.close()

    def test_torn_journal_tail_ignored(self):
        """损坏最后一条日志记录：之前已提交的事务仍在，损坏事务被丢弃。"""
        vol = self.create()
        vol.write(0, [make_block(1)])
        vol.barrier()
        vol.write(10, [make_block(2)])
        vol.barrier()
        # 算出最后一条记录（txn2 的 COMMIT）在文件中的位置并破坏
        jr = vol._journal
        rec_idx = jr.count - 1
        per = BLOCK_SIZE // 32
        blk = jr.start + 1 + rec_idx // per
        off = (rec_idx % per) * 32
        vol.crash()
        fd = os.open(self.path, os.O_RDWR)
        os.pwrite(fd, b"\xde\xad\xbe\xef" * 8, blk * BLOCK_SIZE + off)
        os.close(fd)
        vol2 = SparseVolume.open(self.path)
        self.assertEqual(vol2.read_one(0), make_block(1))   # txn1 保留
        self.assertEqual(vol2.read_one(10), ZERO_BLOCK)     # txn2 丢弃
        vol2.close()

    def test_no_slot_leak_after_crash_cycles(self):
        for _ in range(5):
            vol = SparseVolume.open(self.path) if os.path.exists(self.path) \
                else self.create()
            vol.write(0, [make_block(random.randrange(1 << 30))] * 16)
            if random.random() < 0.5:
                vol.barrier()
            vol.crash()
        vol = SparseVolume.open(self.path)
        stats = vol.allocator_stats()
        self.assertEqual(stats["free"] + stats["pending"] + stats["mapped"], 256)
        vol.close()


class TestDiscard(TempVolMixin):
    def test_discard_zeros_range(self):
        vol = self.create()
        vol.write(0, [make_block(5)] * 128)
        vol.barrier()
        job = vol.discard(32, 64, background=False)
        job.run_to_completion()
        self.assertEqual(vol.read(32, 64), [ZERO_BLOCK] * 64)
        self.assertEqual(vol.read_one(31), make_block(5))
        self.assertEqual(vol.read_one(96), make_block(5))
        vol.close()

    def test_confirmed_discard_survives_crash(self):
        vol = self.create()
        vol.write(0, [make_block(5)] * 64)
        vol.barrier()
        job = vol.discard(0, 64, background=False)
        job.run_to_completion()
        vol.barrier()
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        self.assertEqual(vol2.read(0, 64), [ZERO_BLOCK] * 64)
        vol2.close()

    def test_new_data_survives_background_discard(self):
        """丢弃任务处理期间写入的新数据（已处理区/未处理区）都不能被擦掉。"""
        vol = self.create(num_lbas=512, journal_records=1024)
        vol.write(0, [make_block(1)] * 512)
        vol.barrier()
        job = vol.discard(0, 512, strategy="segmented", background=False)
        for _ in range(4):                       # 处理完块 0..255
            job.step()
        vol.write(4, [make_block(100)] * 4)      # 已处理区的新数据
        vol.write(300, [make_block(200)] * 8)    # 未处理区的新数据
        job.run_to_completion()
        self.assertEqual(vol.read(4, 4), [make_block(100)] * 4)
        self.assertEqual(vol.read(300, 8), [make_block(200)] * 8)
        self.assertEqual(vol.read_one(0), ZERO_BLOCK)
        self.assertEqual(vol.read_one(299), ZERO_BLOCK)
        vol.close()

    def test_old_data_before_discard_is_removed(self):
        """丢弃发起之前完成的写（序号更旧）必须被清掉。"""
        vol = self.create(num_lbas=512, journal_records=1024)
        vol.write(0, [make_block(1)] * 512)
        vol.barrier()
        job = vol.discard(0, 512, strategy="segmented", background=False)
        job.run_to_completion()
        self.assertEqual(vol.read(0, 512), [ZERO_BLOCK] * 512)
        vol.close()

    def test_discard_frees_slots_after_barrier(self):
        vol = self.create(num_lbas=128, journal_records=512)
        vol.write(0, [make_block(1)] * 128)
        vol.barrier()
        before = vol.allocator_stats()["free"]
        job = vol.discard(0, 128, background=False)
        job.run_to_completion()
        mid = vol.allocator_stats()
        self.assertEqual(mid["free"], before)          # 未确认前不可复用
        self.assertEqual(mid["pending"], 128)
        vol.barrier()
        self.assertEqual(vol.allocator_stats()["free"], before + 128)
        vol.close()


class TestReadBlocking(TempVolMixin):
    def _measure(self, strategy):
        path = os.path.join(self.tmp, f"rb-{strategy}.vol")
        vol = SparseVolume.create(path, num_lbas=1024, journal_records=1024)
        vol.write(0, [make_block(3)] * 512)
        vol.barrier()
        stats = LockStats()
        stop = threading.Event()
        counters = [0]

        def reader():
            # 读一块、"用"一块（think time），不是纯自旋抢锁
            while not stop.is_set():
                vol.read(random.randrange(512), stats=stats)
                counters[0] += 1
                time.sleep(0.0005)

        readers = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
        for r in readers:
            r.start()
        try:
            time.sleep(0.02)
            with stats._lk:
                stats.count, stats.total, stats.max = 0, 0.0, 0.0
            counters[0] = 0
            job = vol.discard(0, 512, strategy=strategy, background=True,
                              seg_delay=0.005)
            job.wait()
        finally:
            stop.set()
            for r in readers:
                r.join()
        vol.close()
        n, total, mx = stats.snapshot()
        return n, total, mx, counters[0]

    def test_segmented_blocks_readers_less(self):
        n_w, total_w, max_w, reads_w = self._measure("whole")
        n_s, total_s, max_s, reads_s = self._measure("segmented")
        # 整段锁定：单次阻塞≈整个任务时长；分段：≈一段的处理时间
        self.assertGreater(max_w, max_s * 3)
        # 整段锁定期间读几乎停摆；分段期间读基本不停
        self.assertGreater(reads_s, reads_w * 4)


class TestModelVerification(TempVolMixin):
    def test_confirmed_vs_unconfirmed_block_by_block(self):
        vol = self.create()
        model = Model(256)
        a = [0x1000 + i for i in range(32)]
        vol.write(0, [make_block(t) for t in a])
        model.write(0, a)
        vol.barrier()
        model.confirm()
        b = [0x2000 + i for i in range(32)]
        vol.write(64, [make_block(t) for t in b])   # 未确认
        model.write(64, b)
        vol.crash()
        vol2 = SparseVolume.open(self.path)
        report = verify_blocks(vol2.read_one, model)
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.confirmed_exact, 256 - 32)  # A 与未触碰区
        self.assertEqual(report.unconfirmed_dropped, 32)    # B 从未落盘
        vol2.close()

    def test_fuzz_with_crash(self):
        for seed in (1, 2, 3):
            rng = random.Random(seed)
            path = os.path.join(self.tmp, f"fz{seed}.vol")
            vol = SparseVolume.create(path, num_lbas=256, journal_records=4096)
            model = Model(256)
            tag = 1
            for _ in range(150):
                op = rng.random()
                if op < 0.5:
                    start = rng.randrange(0, 250)
                    n = rng.randrange(1, 7)
                    tags = list(range(tag, tag + n))
                    tag += n
                    vol.write(start, [make_block(t) for t in tags])
                    model.write(start, tags)
                elif op < 0.7:
                    start = rng.randrange(0, 192)
                    n = rng.randrange(1, 64)
                    job = vol.discard(start, n, background=False)
                    job.run_to_completion()
                    model.discard(start, n)
                elif op < 0.9:
                    vol.barrier()
                    model.confirm()
                else:
                    vol.checkpoint()
                    model.confirm()
            if rng.random() < 0.5:
                vol.barrier()
                model.confirm()
            vol.crash()
            vol2 = SparseVolume.open(path)
            report = verify_blocks(vol2.read_one, model)
            self.assertTrue(report.ok, f"seed={seed}\n{report.summary()}")
            vol2.close()


if __name__ == "__main__":
    unittest.main()
