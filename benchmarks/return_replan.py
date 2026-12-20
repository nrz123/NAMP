"""不用观察器、分叉或精确值，逐轨迹重跑冻结控制器核对 R163。"""

import argparse
from multiprocessing import get_context

from experiments.diverse import read
from experiments.reliable import evaluate
from experiments.return_trace import ARCHIVE, GROUPS, PRIOR, target
from namp.training import _digest


def check(pair):
    g, c = pair
    recorded = read(target(ARCHIVE, g, c))["main"]
    plain = evaluate(PRIOR, "buffer", g, "r32", c)
    # 环境返回元组，加载 JSON 后为列表。用同一个序列化器比较所有字段。
    assert _digest(plain) == _digest(recorded), (g, c)
    return g, c, len(plain["steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for record in pool.imap_unordered(check, GROUPS):
            print(*record, flush=True)
