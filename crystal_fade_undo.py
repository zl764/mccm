"""撤销语义对并发的影响：淡出 vs 硬删除。

用户观点：回退/删除不必破坏单调性 —— "用到的点亮，用不到的淡出"。
本实验验证：
  - 纯生长：无共享写，加速比高（基准）
  - 淡出撤销：alpha 1→0 单调减，仍是本地状态变化 → 加速比应保持
  - 硬删除撤销：真正从共享结构移除+重建，需全局锁 → 加速比应崩塌

若结果符合预期，则证明"单调淡出"保住了无锁并发前提，
只有"任意读写/硬删除"才需要全局协调（我上一轮的错误假设）。

运行: python crystal_fade_undo.py
"""
import math
import time
import threading
from multiprocessing.pool import ThreadPool

import numpy as np

N_GRAINS = 8
N_PTS = 220
ROUNDS = 18
FADE_STEPS = 15       # 撤销过渡的帧数
ARMS = 6
SEED = 2026


def local_state(gid):
    """worker 自带局部状态（不跨线程传大数组）。"""
    rng = np.random.RandomState(SEED + gid)
    ang0 = gid * 2 * math.pi / N_GRAINS
    center = np.array([math.cos(ang0), math.sin(ang0)]) * 1.6
    phase = gid * 2 * np.pi / (N_GRAINS * ARMS)
    pts = []
    for a in range(ARMS):
        ang = phase + a * 2 * np.pi / ARMS
        d = np.array([math.cos(ang), math.sin(ang)])
        for k in range(N_PTS // ARMS):
            pts.append(center + d * (0.05 + 0.004 * k))
    return np.array(pts)


def local_grow(pts):
    """局部 O(M²) 最近邻生长 —— 纯本地，无共享写。"""
    rng = np.random.RandomState(SEED + 2000 + len(pts))
    for _ in range(ROUNDS):
        diff = pts[:, None, :] - pts[None, :, :]
        dist2 = (diff ** 2).sum(axis=2)
        np.fill_diagonal(dist2, np.inf)
        nearest = dist2.argmin(axis=1)
        pts = pts + (pts - pts[nearest]) * 0.0008 + rng.randn(*pts.shape) * 0.0004
    return pts


def work(gid, mode, shared, lock):
    pts = local_grow(local_state(gid))
    alpha = np.ones(len(pts))          # 视觉状态：1=点亮, 0=淡出
    rng = np.random.RandomState(SEED + 3000 + gid)
    fade_idx = rng.choice(len(pts), size=len(pts) // 3, replace=False)

    if mode == "fade":
        # 单调淡出：alpha 1→0，纯本地视觉状态变化，无共享写
        for _ in range(FADE_STEPS):
            alpha[fade_idx] *= 0.86
    elif mode == "hard":
        # 硬删除：真从共享占用结构移除 + 重建，需全局锁 → 串行化
        for step in range(FADE_STEPS):
            with lock:
                # 模拟" mutated state requires global rebuild"：
                # 共享网格里逐点清理 + 重算（临界区内，串行）
                grid = shared["grid"]
                for gi in fade_idx:
                    gx = int((pts[gi, 0] + 3) * 40) % grid.shape[0]
                    gy = int((pts[gi, 1] + 3) * 40) % grid.shape[1]
                    grid[gx, gy] = max(0, grid[gx, gy] - 1)
                shared["version"] += 1
    return gid, float(alpha[fade_idx].mean())


def run(mode, workers, shared, lock):
    t0 = time.perf_counter()
    if workers == 1:
        out = [work(g, mode, shared, lock) for g in range(N_GRAINS)]
    else:
        with ThreadPool(workers) as pool:
            out = pool.map(lambda g: work(g, mode, shared, lock), range(N_GRAINS))
    return time.perf_counter() - t0, out


def main():
    print("配置: %d 晶粒 x %d 点 x %d 轮 + %d 帧撤销过渡" %
          (N_GRAINS, N_PTS, ROUNDS, FADE_STEPS))
    print()
    work(0, "pure", {"grid": np.zeros((8, 8), dtype=int), "version": 0}, threading.Lock())

    base = {}
    for mode, label in [("pure", "纯生长"), ("fade", "淡出撤销"), ("hard", "硬删除撤销")]:
        shared = {"grid": np.zeros((240, 240), dtype=int), "version": 0}
        lock = threading.Lock()
        t1, _ = run(mode, 1, shared, lock)
        base[mode] = t1
        print("%-10s 串行 %6.3f s" % (label, t1))
        line = []
        for p in (2, 4, 8):
            shared = {"grid": np.zeros((240, 240), dtype=int), "version": 0}
            lock = threading.Lock()
            tp, _ = run(mode, p, shared, lock)
            line.append("×%d=%.2fx" % (p, t1 / tp))
        print("           线程 " + "  ".join(line))
    print()
    print("预期：纯生长/淡出撤销加速比相近；硬删除因全局锁加速比显著下降。")


if __name__ == '__main__':
    main()
