"""子进程崩溃工人：真实模拟"进程退出"。

用法：python3 -m sparsevol.crash_worker <volfile> <脚本>

脚本字符（按序执行）：
  W  写 8 块（tag 递增，父进程可据此重建期望）
  F  只 flush 设备（数据落盘，日志/映射不动）——"数据先写、映射没落盘"
  B  barrier（确认此前全部操作）
  C  checkpoint（映射落盘 + 日志复位）
脚本执行完后 os._exit()：不做任何清理，等价于进程被杀。
"""

import os
import sys

from .volume import SparseVolume
from .model import make_block

BLOCKS_PER_W = 8


def main():
    path, script = sys.argv[1], sys.argv[2]
    if os.path.exists(path):
        vol = SparseVolume.open(path)
    else:
        vol = SparseVolume.create(path, num_lbas=256, journal_records=512)
    lba = 0
    tag = 0x5000
    for ch in script:
        if ch == "W":
            vol.write(lba, [make_block(tag + i) for i in range(BLOCKS_PER_W)])
            lba += BLOCKS_PER_W
            tag += BLOCKS_PER_W
        elif ch == "F":
            vol.debug_flush_device()
        elif ch == "B":
            vol.barrier()
        elif ch == "C":
            vol.checkpoint()
        elif ch == "X":
            os._exit(0)  # 进程在此刻被杀：无 close、无 checkpoint
        else:
            raise ValueError(f"unknown op {ch!r}")
    os._exit(0)  # 进程直接退出：无 close、无 checkpoint


if __name__ == "__main__":
    main()
