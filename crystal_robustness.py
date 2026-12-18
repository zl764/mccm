"""结晶并发模型的抗负载干扰性实测。

"抗干扰"分两层，必须分开测：
  A. 结果层：负载/时序/失败是否改变终态？—— 用 I3 已证，这里加"失败重放"验证幂等恢复。
  B. 性能层：一个慢 worker 会不会拖慢其他 worker？—— 无锁 vs 有锁对照。

若 B 中无锁版"其他 worker 完成时间"几乎不变、有锁版显著变长，
则证明单调无锁模型具备抗负载干扰性（无阻塞传播）。

运行: python crystal_robustness.py
"""
import math
import time
import random
import threading
from multiprocessing.pool import ThreadPool

import numpy as np

from crystal_model import GridState, Tag, make_ops, apply_ops, state_fingerprint

N_WORKERS = 8
OPS_PER_WORKER = 40
SLOWDOWN = 0.004          # 慢 worker 每次操作的额外耗时（秒）


def split_ops(ops, n):
    """把 claim 操作按 gid 分给各 worker。"""
    per = {g: [] for g in range(n)}
    for kind, cell, tag in ops:
        if kind == "claim":
            per[tag[1] % n].append((kind, cell, tag))
    return per


# ---------------------------------------------------------------- A. 结果层
def verify_result_robustness(ops):
    """模拟：延迟乱序 + worker 失败重放 -> 终态是否一致。"""
    base_fp = state_fingerprint(apply_ops(ops, list(range(len(ops)))))

    # 干扰1：每个操作前人为"抖动"（不同 worker 不同延迟，用乱序模拟到达时间差）
    rng = random.Random(99)
    shuffled = rng.sample(range(len(ops)), len(ops))
    fp_shuffle = state_fingerprint(apply_ops(ops, shuffled))

    # 干扰2：模拟 worker 3 中途失败——它的操作先应用一半，然后由 worker 0 完整重放
    state = GridState()
    for idx in range(len(ops) // 2):
        kind, cell, tag = ops[idx]
        (state.claim if kind == "claim" else state.retire)(cell, tag)
    # 失败后重放全部（幂等：重复 claim/retire 不改变 grow-only 集合）
    for kind, cell, tag in ops:
        (state.claim if kind == "claim" else state.retire)(cell, tag)
    fp_replay = state_fingerprint(state)

    return {
        "乱序到达一致": fp_shuffle == base_fp,
        "失败重放一致": fp_replay == base_fp,
    }


# ---------------------------------------------------------------- B. 性能层
def run_unlocked(per, slow_gid):
    """无锁单调版：各 worker 独立算，只在结束时合并。

    记录每个 worker 相对本次 run 起点的完成时刻。
    """
    finish = {}

    def work(gid):
        local = GridState()
        for kind, cell, tag in per[gid][:OPS_PER_WORKER]:
            if gid == slow_gid:
                time.sleep(SLOWDOWN)          # 模拟该 worker 负载重
            (local.claim if kind == "claim" else local.retire)(cell, tag)
        finish[gid] = time.perf_counter()
        return local

    t0 = time.perf_counter()
    with ThreadPool(N_WORKERS) as pool:
        parts = pool.map(work, range(N_WORKERS))
    total = time.perf_counter() - t0
    rel = {g: finish[g] - t0 for g in finish}
    merged = GridState()
    for p in parts:
        merged = merged.join(p)
    return total, rel


def run_locked(per, slow_gid):
    """有锁对照版：每次操作都抢全局锁，慢 worker 持锁时阻塞所有人。"""
    shared = GridState()
    lock = threading.Lock()
    finish = {}

    def work(gid):
        for kind, cell, tag in per[gid][:OPS_PER_WORKER]:
            with lock:
                if gid == slow_gid:
                    time.sleep(SLOWDOWN)      # 临界区内变慢 -> 阻塞传播
                (shared.claim if kind == "claim" else shared.retire)(cell, tag)
        finish[gid] = time.perf_counter()

    t0 = time.perf_counter()
    with ThreadPool(N_WORKERS) as pool:
        pool.map(work, range(N_WORKERS))
    total = time.perf_counter() - t0
    return total, {g: finish[g] - t0 for g in finish}


def main():
    ops, _ = make_ops()
    per = split_ops(ops, N_WORKERS)
    # 补足每个 worker 的操作数
    for g in per:
        while len(per[g]) < OPS_PER_WORKER:
            per[g].append(("claim", (g, len(per[g]) % 5), (g * 100 + len(per[g]), g)))

    print("=== 结晶并发模型 · 抗负载干扰性实测 ===")
    print("%d worker · 每 worker %d 操作 · 慢 worker 额外 %.1f ms/操作" %
          (N_WORKERS, OPS_PER_WORKER, SLOWDOWN * 1000))
    print()

    res = verify_result_robustness(ops)
    print("[A 结果层] 乱序到达终态一致=%s  失败重放终态一致=%s" %
          ("✓" if res["乱序到达一致"] else "✗",
           "✓" if res["失败重放一致"] else "✗"))
    print()

    slow = 3
    # 每种配置跑 3 次取中位数，降低噪声
    import statistics

    def median_run(fn, slow_gid, reps=3):
        totals, others, slow_ts = [], [], []
        for _ in range(reps):
            total, rel = fn(per, slow_gid)
            totals.append(total)
            others.append(statistics.mean(rel[g] for g in rel if g != slow_gid))
            if slow_gid >= 0:
                slow_ts.append(rel[slow_gid])
        return (statistics.median(totals),
                statistics.median(others),
                statistics.median(slow_ts) if slow_ts else None)

    u_base, uo_base, _ = median_run(run_unlocked, -1)
    u_int, uo_int, us_int = median_run(run_unlocked, slow)
    l_base, lo_base, _ = median_run(run_locked, -1)
    l_int, lo_int, ls_int = median_run(run_locked, slow)

    print("[B 性能层] 关键指标 = 非慢 worker 的平均完成时刻")
    print("   无锁  其他worker: 基线 %.3f s → 干扰 %.3f s (放大 %.2fx)" %
          (uo_base, uo_int, uo_int / uo_base))
    print("         慢worker自身: %.3f s" % us_int)
    print("   有锁  其他worker: 基线 %.3f s → 干扰 %.3f s (放大 %.2fx)" %
          (lo_base, lo_int, lo_int / lo_base))
    print("         慢worker自身: %.3f s" % ls_int)
    print()
    print("解读：抗干扰 = 慢worker的额外开销不传播到其他worker。")
    print("      终态一致性见 A —— 负载快慢不改变结果，只改变完成时间。")


if __name__ == '__main__':
    main()
