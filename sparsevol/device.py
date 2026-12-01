"""模拟块设备：显式的持久化边界。

write_block() 只写入易失覆盖层（相当于设备/操作系统缓存）；
flush() 是唯一的持久化屏障——此前所有写入原子地变为持久；
crash() 丢弃覆盖层——模拟掉电/进程退出时未落盘的数据全部丢失。

持久状态同步落到一个真实文件里，卷镜像可以脱离进程存在，
因此"进程退出后重新打开卷"是真实可验证的。
"""

import os

BLOCK_SIZE = 4096


class SimBlockDevice:
    def __init__(self, path, total_blocks, block_size=BLOCK_SIZE, create=False):
        self.path = path
        self.bs = block_size
        self.nblocks = total_blocks
        if create:
            self._durable = bytearray(total_blocks * block_size)
            self._fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            os.ftruncate(self._fd, total_blocks * block_size)
        else:
            self._fd = os.open(path, os.O_RDWR)
            size = os.path.getsize(path)
            if size != total_blocks * block_size:
                os.close(self._fd)
                raise ValueError(
                    f"device size mismatch: file={size} expected={total_blocks * block_size}"
                )
            self._durable = bytearray(os.pread(self._fd, size, 0))
        self._overlay = {}  # blkno -> bytes，易失写缓冲
        self.flushes = 0    # 统计：持久化屏障执行次数

    def read_block(self, blkno):
        """读经过覆盖层（与真实设备的缓存一致性一致）。"""
        data = self._overlay.get(blkno)
        if data is not None:
            return data
        off = blkno * self.bs
        return bytes(self._durable[off:off + self.bs])

    def write_block(self, blkno, data):
        """只写易失覆盖层；不 flush 就可能丢。"""
        if not 0 <= blkno < self.nblocks:
            raise ValueError(f"block out of range: {blkno}")
        if len(data) != self.bs:
            raise ValueError(f"block write must be exactly {self.bs} bytes")
        self._overlay[blkno] = bytes(data)

    def flush(self):
        """写屏障：此前所有写入原子变持久。"""
        for blkno, data in self._overlay.items():
            os.pwrite(self._fd, data, blkno * self.bs)
            off = blkno * self.bs
            self._durable[off:off + self.bs] = data
        self._overlay.clear()
        os.fsync(self._fd)
        self.flushes += 1

    def crash(self):
        """模拟掉电/进程退出：未 flush 的写入全部丢失。"""
        self._overlay.clear()

    def close(self):
        try:
            self.flush()
        finally:
            os.close(self._fd)
