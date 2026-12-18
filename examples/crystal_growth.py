"""结晶网络的线性插值生长 —— 演示"lerp 做结晶生长"的几种组织方式。

核心结论：线性插值完全能实现结晶网络的生长。
关键分工：
  - 单调性 / 晶格规则 / 分叉规则  决定"长成什么形状"（拓扑、方向、对称性）
  - 线性插值 lerp(a,b,t)          决定"怎么平滑地长出来"（每一段的推进）

四个场景：
  1. DendriteGrowth     单晶枝晶：六向对称、递归分叉，lerp 逐段生长
  2. PolycrystalGrowth  多晶竞争：多个晶核抢占空间，相遇形成晶界
  3. CrystalVsRandom    对照：同一批点，结晶式(晶向) vs 随机式(最近邻) 并排
  4. DendriteStill      静态预览（快速检查配色/结构）
"""

import math
import random

import numpy as np
from manim import *

config.background_color = "#0E1220"


# ---------------------------------------------------------------- 基础工具
def lerp(a, b, t):
    """线性插值：a、b 为三维向量，t ∈ [0,1]。"""
    return a + (b - a) * t


def clamp01(x):
    return min(1.0, max(0.0, x))


def rot90(v, ccw=True):
    """在 xy 平面内把向量旋转 ±90°。"""
    s = 1 if ccw else -1
    return np.array([-s * v[1], s * v[0], 0.0])


def rotate(v, angle):
    """绕 z 轴旋转任意角度。"""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _blend(c1, c2, a=0.5):
    return rgb_to_color((1 - a) * color_to_rgb(c1) + a * color_to_rgb(c2))


def prepare_segment(start, end, color, width=2.2, opacity=0.9):
    """一条由 ValueTracker 驱动的 lerp 线段，返回 (tracker, line)。"""
    t = ValueTracker(0.0)
    line = VMobject(color=color, stroke_width=width, stroke_opacity=opacity)

    def updater(m):
        tip = lerp(start, end, t.get_value())
        if np.linalg.norm(tip - start) < 1e-9:
            m.set_points_as_corners([start, start + np.array([1e-6, 0, 0])])
        else:
            m.set_points_as_corners([start, tip])

    line.add_updater(updater)
    return t, line


# ---------------------------------------------------------------- 枝晶生成
def build_dendrite(center, n_arms=6, depth=3, seg_len=0.62, shrink=0.66,
                   spread=math.pi / 3, phase=0.0):
    """递归枝晶：每条枝沿当前方向 lerp 生长，末端按 ±spread 分叉。

    返回 [(start, end, level), ...]，level 用于配色/线宽。
    """
    segs = []

    def branch(origin, direction, length, level):
        end = origin + direction * length
        segs.append((origin.copy(), end.copy(), level))
        if level >= depth or length < 0.05:
            return
        # 主枝末端继续，两侧按晶格夹角分叉
        branch(end, direction, length * shrink, level + 1)
        for sign in (+1, -1):
            child_dir = rotate(direction, sign * spread)
            branch(end, child_dir, length * shrink * 0.78, level + 1)

    for k in range(n_arms):
        angle = phase + k * 2 * math.pi / n_arms
        direction = np.array([math.cos(angle), math.sin(angle), 0.0])
        branch(np.array(center, dtype=float), direction, seg_len, 0)
    return segs


# ---------------------------------------------------------------- 多晶顶点
def poisson_disk_points(n, min_dist, width, height, seed=0, k=30):
    """Bridson Poisson-disk 采样，返回均匀且间距 >= min_dist 的点。"""
    rng = random.Random(seed)
    cell = min_dist / math.sqrt(2.0)
    gw = int(math.ceil(width / cell)) + 2
    gh = int(math.ceil(height / cell)) + 2
    grid = [[-1] * gh for _ in range(gw)]

    def to_grid(p):
        return (max(0, min(gw - 1, int((p[0] + width / 2) / cell))),
                max(0, min(gh - 1, int((p[1] + height / 2) / cell))))

    pts, active = [], []
    p0 = np.array([rng.uniform(-width / 2, width / 2),
                   rng.uniform(-height / 2, height / 2), 0.0])
    pts.append(p0)
    active.append(0)
    gx, gy = to_grid(p0)
    grid[gx][gy] = 0

    while active and len(pts) < n:
        ai = rng.randrange(len(active))
        p = pts[active[ai]]
        placed = False
        for _ in range(k):
            r = rng.uniform(min_dist, 2 * min_dist)
            ang = rng.uniform(0, 2 * math.pi)
            q = np.array([p[0] + r * math.cos(ang), p[1] + r * math.sin(ang), 0.0])
            if abs(q[0]) > width / 2 or abs(q[1]) > height / 2:
                continue
            gx, gy = to_grid(q)
            ok = True
            for ix in range(max(0, gx - 2), min(gw, gx + 3)):
                for iy in range(max(0, gy - 2), min(gh, gy + 3)):
                    j = grid[ix][iy]
                    if j >= 0 and np.linalg.norm(pts[j] - q) < min_dist:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                idx = len(pts)
                pts.append(q)
                active.append(idx)
                grid[gx][gy] = idx
                placed = True
                break
        if not placed:
            active.pop(ai)
    return pts[:n]


def farthest_sampling(pts, count, seed=0):
    """最远点采样：挑出尽量分散的晶核。"""
    n = len(pts)
    rng = random.Random(seed)
    chosen = [rng.randrange(n)]
    dists = np.linalg.norm(np.array(pts) - pts[chosen[0]], axis=1)
    while len(chosen) < count:
        idx = int(np.argmax(dists))
        chosen.append(idx)
        dists = np.minimum(dists, np.linalg.norm(np.array(pts) - pts[idx], axis=1))
    return chosen


# ================================================================ 场景 1
class DendriteGrowth(Scene):
    """单晶枝晶：六向对称，递归分叉。生长完全由 lerp 驱动。"""

    DEPTH = 3
    SEG_LEN = 0.85
    SHRINK = 0.68
    SPREAD = math.pi / 3
    GROW_TIME = 1.35        # 每一"层"的生长时长
    LAYER_GAP = 0.34        # 父层生长到第几个比例时子层启动

    def construct(self):
        title = Text("Linear Interpolation · Dendrite Growth", font_size=27,
                     color=WHITE, weight=BOLD).to_edge(UP, buff=0.35)
        subtitle = Text("单晶枝晶 · 六向对称 · 递归分叉逐段 lerp 生长",
                        font_size=17, color="#8FA3C8").next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(subtitle, shift=UP * 0.15), run_time=1.2)

        center = np.array([0.0, -0.15, 0.0])
        segs = build_dendrite(center, n_arms=6, depth=self.DEPTH,
                              seg_len=self.SEG_LEN, shrink=self.SHRINK,
                              spread=self.SPREAD)

        palette = color_gradient([BLUE_C, TEAL_C, GREEN_C, YELLOW_C, RED_C],
                                 self.DEPTH + 1)

        # 晶核
        nucleus = Dot(center, radius=0.09, color=WHITE)
        glow = Circle(radius=0.20, color=WHITE, stroke_width=0, fill_opacity=0.22) \
            .move_to(center).scale(0.4)
        self.play(FadeIn(nucleus), FadeIn(glow), run_time=0.5)

        # 把递归树按 level 分组：同一层同时推进，子层在父层长到 LAYER_GAP 时启动
        by_level = {}
        for s, e, level in segs:
            by_level.setdefault(level, []).append((s, e))

        max_level = max(by_level)
        level_dur = self.GROW_TIME / (max_level + 1)
        trackers = []
        for level in sorted(by_level):
            start_t = level * level_dur * 0.82
            lines = []
            for s, e in by_level[level]:
                color = palette[level]
                width = 2.6 - 0.35 * level
                t, line = prepare_segment(s, e, color, width=max(0.9, width))
                lines.append((t, line))
            self.add(*[ln for _, ln in lines])
            self.play(
                *[t.animate.set_value(1.0) for t, _ in lines],
                run_time=level_dur,
                rate_func=linear,
            )
            trackers.extend(lines)

        for t, line in trackers:
            line.clear_updaters()

        # 枝晶末端结霜：每个最大层的终点闪一下
        tips = [e for s, e, level in segs if level == max_level]
        sparks = VGroup(*[Dot(p, radius=0.035, color=WHITE) for p in tips])
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in sparks],
                              lag_ratio=0.02), run_time=0.9)
        self.play(self.play_nucleus_pulse(glow), run_time=0.7)
        self.wait(0.5)

    @staticmethod
    def play_nucleus_pulse(glow):
        return glow.animate.scale(2.3).set_fill(opacity=0.05)


# ================================================================ 场景 2
class PolycrystalGrowth(Scene):
    """多晶竞争：每个晶核沿 6 条晶向同时推进，相遇处形成晶界。

    模型：每个晶核 = 一个晶粒，拥有 6 条"晶臂"(arm)，每条沿固定晶向以
    恒定步长前进；所有晶臂每轮同步用 lerp 推进一段。若前方遇到别的晶粒
    的领地（同一位置已被别的晶臂占据）或画布边界，则该晶臂停止 —— 停下的
    位置就是晶界。这样每个晶粒长成一块多边形区域，整体拼成多晶组织。
    """

    N_SEEDS = 8
    ARM_DIRS = 6          # 六方晶向
    STEP = 0.30           # 每轮推进距离
    MAX_ROUNDS = 16
    ROUND_TIME = 0.34
    OCCUPY_R = 0.34       # 晶臂"占领半径"：别的晶粒不可进入
    X_HALF = 6.2
    Y_HALF = 3.05

    def construct(self):
        title = Text("Linear Interpolation · Polycrystal", font_size=27,
                     color=WHITE, weight=BOLD).to_edge(UP, buff=0.35)
        subtitle = Text("多晶核并发抢占 · 各自插值生长 · 相遇成晶界",
                        font_size=17, color="#8FA3C8").next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(subtitle, shift=UP * 0.15), run_time=1.2)

        pts = poisson_disk_points(200, 0.32, 2 * self.X_HALF, 2 * self.Y_HALF, seed=2026)
        pts = [p + np.array([0, -0.15, 0]) for p in pts]
        seeds = farthest_sampling(pts, self.N_SEEDS, seed=7)
        seed_pts = [pts[s] for s in seeds]

        palette = color_gradient([BLUE_C, TEAL_C, GREEN_C, YELLOW_C, RED_C, PURPLE_C],
                                 len(seeds))

        dim = "#33405C"
        dots = VGroup(*[Dot(p, radius=0.016, color=dim) for p in pts])
        self.play(FadeIn(dots, shift=UP * 0.06), run_time=0.8)

        # 点亮晶核
        cores = VGroup(*[Dot(seed_pts[k], radius=0.08, color=palette[k])
                         for k in range(len(seeds))])
        self.play(LaggedStart(*[FadeIn(c, scale=0.4) for c in cores],
                              lag_ratio=0.05), run_time=0.6)

        # 每条晶臂：{owner, dir, pos, alive}
        arms = []
        for k, sp in enumerate(seed_pts):
            phase = 2 * math.pi * k / self.ARM_DIRS  # 晶粒取向错开，更自然
            for a in range(self.ARM_DIRS):
                ang = phase + a * 2 * math.pi / self.ARM_DIRS
                d = np.array([math.cos(ang), math.sin(ang), 0.0])
                arms.append({"owner": k, "dir": d, "pos": sp.copy(), "alive": True})

        def out_of_frame(p):
            return abs(p[0]) > self.X_HALF - 0.15 or abs(p[1] - (-0.15)) > self.Y_HALF - 0.15

        for rnd in range(self.MAX_ROUNDS):
            # 只读快照：本轮开始时所有活跃晶臂的前端位置 + 归属
            snap = [(i, a["owner"], a["pos"].copy())
                    for i, a in enumerate(arms) if a["alive"]]
            if not snap:
                break

            moves = []
            for i, owner, cur in snap:
                nxt = cur + arms[i]["dir"] * self.STEP
                # 越界 -> 停
                if out_of_frame(nxt):
                    arms[i]["alive"] = False
                    continue
                # 撞上别的晶粒已占领的前端 -> 停（该点即晶界）
                hit = any(own != owner and np.linalg.norm(nxt - op) < self.OCCUPY_R
                          for _, own, op in snap)
                if hit:
                    arms[i]["alive"] = False
                    continue
                arms[i]["pos"] = nxt
                moves.append((i, owner, cur, nxt))

            if not moves:
                break

            segs = []
            for i, owner, s, e in moves:
                t, line = prepare_segment(s, e, palette[owner],
                                          width=max(0.7, 2.2 - 0.07 * rnd),
                                          opacity=0.85)
                segs.append((t, line))
            self.add(*[ln for _, ln in segs])
            self.play(*[t.animate.set_value(1.0) for t, _ in segs],
                      run_time=self.ROUND_TIME, rate_func=linear)
            for t, line in segs:
                line.clear_updaters()

        # 晶界标记：相邻晶粒、彼此前端距离很近的晶臂之间画一个"握手"光环
        alive_pos = [(a["owner"], a["pos"]) for a in arms]
        boundaries = []
        for i in range(len(alive_pos)):
            for j in range(i + 1, len(alive_pos)):
                oi, pi = alive_pos[i]
                oj, pj = alive_pos[j]
                if oi != oj and np.linalg.norm(pi - pj) < self.OCCUPY_R * 1.35:
                    boundaries.append((oi, oj, (pi + pj) / 2))
        if boundaries:
            rings = VGroup(*[
                Circle(radius=0.06, color=_blend(palette[oi], palette[oj]),
                       stroke_width=2.2).move_to(mid)
                for oi, oj, mid in boundaries[:60]
            ])
            self.add(*rings)
            self.play(*[r.animate.scale(2.2).set_stroke(opacity=0) for r in rings],
                      run_time=0.5)

        self.wait(0.6)


# ================================================================ 场景 3
class CrystalVsRandom(Scene):
    """对照实验：同一批点，结晶式(晶向分叉) vs 随机式(最近邻) 并行生长。"""

    def construct(self):
        title = Text("Crystal vs Random · Same Points", font_size=26,
                     color=WHITE, weight=BOLD).to_edge(UP, buff=0.30)
        subtitle = Text("同点位 · 左：结晶式晶向生长 / 右：随机最近邻生长",
                        font_size=16, color="#8FA3C8").next_to(title, DOWN, buff=0.10)
        self.play(Write(title), FadeIn(subtitle, shift=UP * 0.12), run_time=1.0)

        base = poisson_disk_points(24, 0.6, 3.4, 4.0, seed=2026)
        base = [p + np.array([0, -0.2, 0]) for p in base]

        left_offset = np.array([-3.6, 0, 0])
        right_offset = np.array([3.6, 0, 0])

        left_label = Text("结晶式 (crystal)", font_size=17, color=TEAL_C) \
            .move_to([-3.6, -3.1, 0])
        right_label = Text("随机式 (random)", font_size=17, color=GOLD_C) \
            .move_to([3.6, -3.1, 0])
        self.play(FadeIn(left_label), FadeIn(right_label), run_time=0.5)

        # 左：以中心为核，六向晶格 + 分叉
        lc = np.array([-3.6, -0.1, 0])
        lsegs = build_dendrite(lc, n_arms=6, depth=3, seg_len=0.48,
                               shrink=0.66, spread=math.pi / 3)
        lpal = color_gradient([BLUE_C, TEAL_C, GREEN_C, YELLOW_C], 4)
        lby = {}
        for s, e, lv in lsegs:
            lby.setdefault(lv, []).append((s, e))

        # 右：从最左点出发，贪心最近邻单链
        rp = [p + right_offset for p in base]
        start = int(np.argmin([p[0] for p in rp]))
        order = [start]
        unvisited = set(range(len(rp))) - {start}
        while unvisited:
            cur = rp[order[-1]]
            nxt = min(unvisited, key=lambda i: np.linalg.norm(rp[i] - cur))
            order.append(nxt)
            unvisited.remove(nxt)
        rpal = color_gradient([GOLD_C, RED_C, MAROON_C], len(order))

        left_core = Dot(lc, radius=0.07, color=WHITE)
        self.play(FadeIn(left_core), run_time=0.3)

        # 左：逐层 lerp
        maxlv = max(lby)
        ldur = 3.6 / (maxlv + 1)
        lall = []
        for lv in sorted(lby):
            lines = []
            for s, e in lby[lv]:
                t, line = prepare_segment(s, e, lpal[lv], width=max(0.8, 2.2 - 0.3 * lv))
                lines.append((t, line))
            self.add(*[ln for _, ln in lines])
            self.play(*[t.animate.set_value(1.0) for t, _ in lines],
                      run_time=ldur, rate_func=linear)
            lall.extend(lines)

        # 右：逐段 lerp
        rall = []
        rdur = 3.6 / max(1, len(order) - 1)
        for step in range(len(order) - 1):
            a, b = order[step], order[step + 1]
            t, line = prepare_segment(rp[a], rp[b], rpal[step + 1], width=2.0)
            self.add(line)
            self.play(t.animate.set_value(1.0), run_time=rdur, rate_func=linear)
            line.clear_updaters()
            rall.append((t, line))

        for t, line in lall:
            line.clear_updaters()
        self.wait(0.6)


# ================================================================ 静态预览
class DendriteStill(DendriteGrowth):
    def construct(self):
        center = np.array([0.0, -0.15, 0.0])
        segs = build_dendrite(center, n_arms=6, depth=self.DEPTH,
                              seg_len=self.SEG_LEN, shrink=self.SHRINK,
                              spread=self.SPREAD)
        palette = color_gradient([BLUE_C, TEAL_C, GREEN_C, YELLOW_C, RED_C],
                                 self.DEPTH + 1)
        mobs = [VMobject(color=palette[lv],
                         stroke_width=max(0.9, 2.6 - 0.35 * lv))
                .set_points_as_corners([s, e])
                for s, e, lv in segs]
        self.add(*mobs)
        self.add(Dot(center, radius=0.09, color=WHITE))
        self.wait(1)
