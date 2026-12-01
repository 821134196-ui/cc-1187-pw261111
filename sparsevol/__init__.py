"""稀疏卷本地块映射层。

- 空洞读零，逐块交付
- 显式写屏障 + 恢复日志（WAL）保证崩溃一致
- 后台分段丢弃，写序号守卫防止新数据被擦掉
- 整段锁定 vs 分段更新的读阻塞对比
"""

from .device import SimBlockDevice, BLOCK_SIZE
from .volume import (
    SparseVolume, DiscardJob, LockStats,
    VolumeError, VolumeFull, VolumeClosed,
    HOLE, SEG_BLOCKS,
)
from .model import (
    Model, VerifyReport, make_block, classify_block, verify_blocks, ZERO_BLOCK,
)

__version__ = "0.1.0"
__all__ = [
    "SimBlockDevice", "BLOCK_SIZE",
    "SparseVolume", "DiscardJob", "LockStats",
    "VolumeError", "VolumeFull", "VolumeClosed",
    "HOLE", "SEG_BLOCKS",
    "Model", "VerifyReport", "make_block", "classify_block",
    "verify_blocks", "ZERO_BLOCK",
]
