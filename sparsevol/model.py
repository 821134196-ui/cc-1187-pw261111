"""验证模型：逐块核对已确认与未确认写入的不同结果。

每个数据块由 tag 确定性生成（块头 8 字节为 tag，其余为 blake2b 填充），
因此验证器能识别：
  - 块来自哪一次写入（tag）
  - 块是否被撕裂（内容与其 tag 的期望填充不符）
  - 块是否为全零（空洞 / 已丢弃）

Model 跟踪每个 LBA 的"已确认值"与"未确认候选值"：
  - barrier()/checkpoint() 之后，之前的全部操作变为已确认（confirm()）
  - 崩溃恢复后，每个块的合法值 = {已确认值} ∪ {其后的未确认候选}
  - 没有未确认操作的块必须严格等于已确认值（已确认写不得丢失）
"""

import hashlib
import struct
from dataclasses import dataclass, field

from .device import BLOCK_SIZE

ZERO_BLOCK = b"\x00" * BLOCK_SIZE


def make_block(tag):
    """由 tag 生成确定性的 4096 字节数据块。"""
    assert 0 <= tag < 2 ** 63
    digest = hashlib.blake2b(struct.pack("<Q", tag), digest_size=32).digest()
    body = (digest * ((BLOCK_SIZE - 8) // 32 + 1))[: BLOCK_SIZE - 8]
    return struct.pack("<Q", tag) + body


def classify_block(data):
    """-> ('zero', None) | ('pattern', tag) | ('corrupt', None)"""
    if data == ZERO_BLOCK:
        return ("zero", None)
    if len(data) != BLOCK_SIZE:
        return ("corrupt", None)
    (tag,) = struct.unpack("<Q", data[:8])
    if make_block(tag) == data:
        return ("pattern", tag)
    return ("corrupt", None)


class Model:
    """影子模型：记录每个 LBA 已确认的值（tag 或 None=零）与未确认候选。"""

    def __init__(self, num_lbas):
        self.n = num_lbas
        self.confirmed = [None] * num_lbas      # 最后一次已确认操作的值
        self.unconfirmed = [[] for _ in range(num_lbas)]  # 其后的未确认候选（有序）

    def write(self, start, tags):
        for i, t in enumerate(tags):
            self.unconfirmed[start + i].append(t)

    def discard(self, start, count):
        for lba in range(start, start + count):
            self.unconfirmed[lba].append(None)

    def confirm(self):
        """barrier / checkpoint 完成：此前所有操作变为已确认。"""
        for i in range(self.n):
            if self.unconfirmed[i]:
                self.confirmed[i] = self.unconfirmed[i][-1]
                self.unconfirmed[i] = []


@dataclass
class VerifyReport:
    n: int = 0
    confirmed_exact: int = 0        # 无未确认干扰且与已确认值一致（含已确认写在场、已确认丢弃为零）
    unconfirmed_kept: int = 0       # 未确认写/丢弃被保留（允许：被检查点持久化过）
    unconfirmed_dropped: int = 0    # 未确认写/丢弃被丢弃（允许：从未落盘）
    failures: list = field(default_factory=list)  # (lba, kind, detail)

    @property
    def ok(self):
        return not self.failures

    def summary(self):
        lines = [
            f"blocks={self.n} confirmed_exact={self.confirmed_exact} "
            f"unconfirmed_kept={self.unconfirmed_kept} "
            f"unconfirmed_dropped={self.unconfirmed_dropped} "
            f"failures={len(self.failures)}"
        ]
        for lba, kind, detail in self.failures[:10]:
            lines.append(f"  FAIL lba={lba} {kind}: {detail}")
        return "\n".join(lines)


def verify_blocks(read_block, model):
    """逐块核对。read_block(lba) -> bytes(4096)。

    判定规则（崩溃恢复后的持久状态）：
      - 块值必须 ∈ {已确认值} ∪ {未确认候选}；否则为意外值（数据损坏）
      - 撕裂块（不是任何合法 tag 的完整内容，也不是全零）直接失败
      - 无未确认候选时，块必须严格等于已确认值（已确认写丢失 = 失败）
    """
    report = VerifyReport(n=model.n)
    for lba in range(model.n):
        kind, tag = classify_block(read_block(lba))
        if kind == "corrupt":
            report.failures.append((lba, "corrupt-block", "torn/foreign block content"))
            continue
        val = tag if kind == "pattern" else None
        allowed = {model.confirmed[lba], *model.unconfirmed[lba]}
        if val not in allowed:
            report.failures.append(
                (lba, "unexpected-value",
                 f"got {'zeros' if val is None else f'tag={val}'}; "
                 f"confirmed={model.confirmed[lba]} unconfirmed={model.unconfirmed[lba]}")
            )
            continue
        if not model.unconfirmed[lba]:
            report.confirmed_exact += 1
        elif val == model.confirmed[lba]:
            report.unconfirmed_dropped += 1
        else:
            report.unconfirmed_kept += 1
    return report
