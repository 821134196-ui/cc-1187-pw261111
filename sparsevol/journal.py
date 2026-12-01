"""恢复日志（WAL）。

记录类型：
  WRITE_MAP   lba -> slot        映射一个数据块
  UNMAP_RANGE start,count        解除一段映射（discard 按段记录）
  COMMIT      txn                事务提交点；只有带有效 COMMIT 的事务才会被重放

COMMIT 携带该事务的记录数和 CRC，可识别撕裂/损坏的尾部记录：
损坏记录之后的内容一律忽略，之前已提交的事务不受影响。

日志在检查点（映射表落盘）后整体复位，epoch+1 防止旧记录被误重放。
"""

import struct
import zlib

from .device import BLOCK_SIZE

# 记录 32 字节：type u8, flags u8, reserved u16, txn u64, seq u64, lba u32, aux u32, crc u32
REC = struct.Struct("<BBHQQIII")
REC_SIZE = REC.size  # 32
# 头部 32 字节：magic 8s, epoch u64, count u64, reserved u32, crc u32
HDR = struct.Struct("<8sQQII")
MAGIC = b"SVJRNAL1"

T_WRITE_MAP = 1
T_UNMAP = 2
T_COMMIT = 3


def pack_rec(rtype, txn, seq, lba, aux):
    body = REC.pack(rtype, 0, 0, txn, seq, lba, aux, 0)
    crc = zlib.crc32(body[:28]) & 0xFFFFFFFF
    return REC.pack(rtype, 0, 0, txn, seq, lba, aux, crc)


def unpack_rec(buf):
    rtype, _flags, _rsv, txn, seq, lba, aux, crc = REC.unpack(buf)
    if zlib.crc32(buf[:28]) & 0xFFFFFFFF != crc:
        return None
    return (rtype, txn, seq, lba, aux)


def txn_crc(packed_records):
    """一个事务全部记录（不含 COMMIT 本身）前 28 字节拼接后的 CRC。"""
    c = 0
    for rec in packed_records:
        c = zlib.crc32(rec[:28], c)
    return c & 0xFFFFFFFF


class Journal:
    """固定区域的追加式日志。所有 stage_* 只写设备覆盖层，flush 顺序由调用方保证。"""

    def __init__(self, dev, start_block, capacity_records, block_size=BLOCK_SIZE):
        self.dev = dev
        self.start = start_block
        self.capacity = capacity_records
        self.bs = block_size
        self.epoch = 0
        self.count = 0

    # ---------- 持久化操作（只写覆盖层） ----------

    def stage_header(self):
        body = HDR.pack(MAGIC, self.epoch, self.count, 0, 0)
        hdr = HDR.pack(MAGIC, self.epoch, self.count, 0,
                       zlib.crc32(body[:28]) & 0xFFFFFFFF)
        self.dev.write_block(self.start, hdr + b"\x00" * (self.bs - HDR.size))

    def stage_append(self, packed_records):
        """把已打包的记录追加到日志区（读-改-写部分填充的块）。"""
        per_block = self.bs // REC_SIZE
        idx = self.count
        if idx + len(packed_records) > self.capacity:
            raise ValueError("journal full; checkpoint required")
        touched = {}
        for rec in packed_records:
            blk = idx // per_block
            off = (idx % per_block) * REC_SIZE
            buf = touched.get(blk)
            if buf is None:
                buf = touched[blk] = bytearray(self.dev.read_block(self.start + 1 + blk))
            buf[off:off + REC_SIZE] = rec
            idx += 1
        for blk, buf in touched.items():
            self.dev.write_block(self.start + 1 + blk, bytes(buf))
        self.count = idx
        self.stage_header()

    def stage_reset(self):
        """检查点完成后复位日志。epoch+1，旧记录不再属于本纪元。"""
        self.epoch += 1
        self.count = 0
        self.stage_header()

    # ---------- 恢复 ----------

    def load_records(self):
        """从持久状态读回全部有效记录；头部损坏视为空日志。"""
        hdr = self.dev.read_block(self.start)
        magic, epoch, count, _rsv, crc = HDR.unpack(hdr[:HDR.size])
        if magic != MAGIC or (zlib.crc32(hdr[:28]) & 0xFFFFFFFF) != crc:
            self.epoch, self.count = 1, 0
            return []
        self.epoch = epoch
        per_block = self.bs // REC_SIZE
        recs = []
        for i in range(min(count, self.capacity)):
            blk = self.start + 1 + (i // per_block)
            off = (i % per_block) * REC_SIZE
            rec = unpack_rec(self.dev.read_block(blk)[off:off + REC_SIZE])
            if rec is None:
                break  # 撕裂的尾部：到此为止
            recs.append(rec)
        self.count = len(recs)
        return recs
