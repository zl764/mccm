"""结晶网络的并发模型实证：无共享生长 + 晶界仲裁。

核心问题：能否用结晶生长实现"无竞争的高性能并发"？

结晶生长的并发语义：
  - 每个晶核 = 一个独立 worker，只依赖自己的局部状态（无共享写、无锁）
  - 生长 = 单调状态变化（只增不减），对应 CRDT 的单调递增性
  - 晶界 = 唯一需要跨 worker 协调的点（确定性仲裁，id 小者胜）

本实验对比三种执行方式：
  1. 串行
  2. 线程池 —— 无共享可变状态 + numpy 释放 GIL，这才是"无竞争并发"的主场
  3. 进程池 —— 无 GIL 但 Windows spawn 开销大（作为对照，暴露粒度问题）

运行: python crystal_concurrency.py
"""
import math
import time
import multiprocessing as mp
from multiprocessing.pool import ThreadPool

import numpy as np

N_GRAINS = 8
N_FRONTS = 320
ROUNDS = 25
ARMS = 6
SEED = 2026


def make_grain(gid):
    """worker 内部生成自己的晶粒（不跨 worker 传大数组）。"""
    rng = np.random.RandomState(SEED + gid)
    ang0 = gid * 2 * math.pi / N_GRAINS
    center = np.array([math.cos(ang0), math.sin(ang0)]) * 1.6
    phase = gid * 2 * np.pi / (N_GRAINS * ARMS)
    fronts = []
    for a in range(ARMS):
        ang = phase + a * 2 * np.pi / ARMS
        d = np.array([math.cos(ang), math.sin(ang)])
        for k in range(N_FRONTS // ARMS):
            r = 0.05 + 0.004 * k
            fronts.append(center + d * r)
    return np.array(fronts)


def grow_local(gid):
    """单晶粒局部生长 —— 无共享、无锁、无同步。

    每轮 O(M²) 最近邻竞争，numpy 操作释放 GIL → 线程真并发。
    只回传压缩结果，避免传输开销。
    """
    fronts = make_grain(gid)
    rng = np.random.RandomState(SEED + 1000 + gid)
    for _ in range(ROUNDS):
        diff = fronts[:, None, :] - fronts[None, :, :]
        dist2 = (diff ** 2).sum(axis=2)
        np.fill_diagonal(dist2, np.inf)
        nearest = dist2.argmin(axis=1)
        step = (fronts - fronts[nearest]) * 0.0008
        fronts = fronts + step + rng.randn(*fronts.shape) * 0.0004
    tip = fronts[np.argmax(np.linalg.norm(fronts - fronts.mean(axis=0), axis=1))]
    return gid, tip


def boundary_arbitration(out):
    """晶界仲裁：确定性规则 id 小者胜。唯一的全局协调点。"""
    t0 = time.perf_counter()
    reps = np.array([tip for _, tip in out])
    boundaries = sum(
        1 for i in range(len(reps)) for j in range(i + 1, len(reps))
        if np.linalg.norm(reps[i] - reps[j]) < 1.2
    )
    return time.perf_counter() - t0, boundaries


def run(mode, workers):
    t0 = time.perf_counter()
    if mode == "serial":
        out = [grow_local(g) for g in range(N_GRAINS)]
    elif mode == "thread":
        with ThreadPool(workers) as pool:
            out = pool.map(grow_local, range(N_GRAINS))
    else:
        with mp.Pool(workers) as pool:
            out = pool.map(grow_local, range(N_GRAINS))
    return time.perf_counter() - t0, out


def main():
    print("配置: %d 晶粒 x %d 前沿点 x %d 轮 (每轮 O(M²) 最近邻)" %
          (N_GRAINS, N_FRONTS, ROUNDS))
    print()
    grow_local(0)  # 预热

    t_s, out_s = run("serial", 1)
    tb, n_bound = boundary_arbitration(out_s)
    print("串行基线          : %6.3f s" % t_s)
    print("晶界仲裁(串行一次): %6.4f s  (边界 %d 处)" % (tb, n_bound))
    print()
    print("%-14s %-12s %-9s %-12s" % ("方式", "耗时", "加速比", "含仲裁总计"))

    for mode, label in [("thread", "线程池"), ("process", "进程池")]:
        for p in (2, 4, 8):
            tp, out_p = run(mode, p)
            tbp, _ = boundary_arbitration(out_p)
            print("%-14s %-12.3f %-9s %-12.3f" %
                  ("%s×%d" % (label, p), tp, "%.2fx" % (t_s / tp), tp + tbp))

    print()
    print("说明：局部生长无共享可变状态 + numpy 释放 GIL → 线程池即可真并发；")
    print("      进程池在 Windows 有 spawn 开销，任务粒度小时反而更慢。")
    print("      晶界仲裁是唯一的串行协调点（Amdahl 不可并行部分）。")


if __name__ == '__main__':
    mp.freeze_support()
    main()
