"""3D 结晶网络生长动画（折叠版）—— MCCM 的三维可视化。

关键：直接渲染 N³ 个独立立方体太慢（6³=216 个 mesh，每帧数秒）。
     先用 MCCM 的折叠把 f×f×f 合成一个单元（owner = 成员 argmin），
     6³ → 3³ = 27 个对象，渲染快约 8 倍——动画本身就在演示折叠省资源。

场景：
  1. Crystal3DGrowth   折叠后的 3D 生长动画（逐层推进 + 晶界高亮 + 相机旋转）
  2. Crystal3DCompare  折叠前后对比：全精度(左) vs 折叠(右)，展示信息/对象数权衡
  3. Crystal3DStill    静态预览（折叠版，快速检查视觉）

用法（在 manimations/ 下）:
  .venv/Scripts/manim -pql crystal_3d.py Crystal3DStill
  .venv/Scripts/manim -pql crystal_3d.py Crystal3DGrowth
"""

import numpy as np
from manim import *

config.background_color = "#0E1220"
config.frame_rate = 15


# ---------------------------------------------------------------- 3D 结晶内核
def build_crystal(n=6, centers=None):
    """3D 体素网格，每格 owner = argmin(曼哈顿距离, id)。返回 shell 分组。"""
    if centers is None:
        centers = [(1, 1, 1), (n - 2, n - 2, 1),
                   (1, n - 2, n - 2), (n - 2, 1, n - 2)]
    shells = {}
    for k in range(n):
        for j in range(n):
            for i in range(n):
                best = None; second = None
                for gid, c in enumerate(centers):
                    d = abs(i - c[0]) + abs(j - c[1]) + abs(k - c[2])
                    tag = (d, gid)
                    if best is None or tag < best:
                        second = best; best = tag
                    elif second is None or tag < second:
                        second = tag
                d, gid = best
                boundary = second is not None and second[0] == d
                shells.setdefault(d, []).append((i, j, k, gid, boundary))
    return shells, centers


def fold3(shells, n, f):
    """3D 折叠：f³ 格 → 1 单元，owner = 成员 argmin。返回按 shell 分组的折叠单元。"""
    Nf = n // f
    # 每个折叠单元收集成员
    units = {}
    for d, cells in shells.items():
        for (i, j, k, gid, boundary) in cells:
            ui, uj, uk = i // f, j // f, k // f
            key = (ui, uj, uk)
            # owner 取成员最优（priority 越小越优，gid 平局）
            tag = (d, gid)
            if key not in units or tag < units[key][0]:
                units[key] = (tag, boundary or (key in units and units[key][1]))
    # 按折叠单元中心的 shell 重新分组
    folded = {}
    for (ui, uj, uk), (tag, boundary) in units.items():
        d = abs(ui - (Nf - 1) / 2) + abs(uj - (Nf - 1) / 2) + abs(uk - (Nf - 1) / 2)
        d = int(round(d))
        folded.setdefault(d, []).append((ui, uj, uk, tag[1], boundary))
    return folded, Nf


GRAIN_COLORS = [BLUE_C, YELLOW_C, TEAL_C, PURPLE_C]


def voxel_pos(i, j, k, n, scale=0.70):
    return np.array([(i - (n - 1) / 2) * scale,
                     (j - (n - 1) / 2) * scale,
                     (k - (n - 1) / 2) * scale])


def make_voxel(i, j, k, n, color, boundary=False, scale=0.70):
    size = scale * 0.85
    cube = Cube(side_length=size, fill_color=color, fill_opacity=0.88,
                stroke_color=WHITE if boundary else color,
                stroke_width=1.0 if boundary else 0.25,
                stroke_opacity=0.9 if boundary else 0.35)
    cube.move_to(voxel_pos(i, j, k, n, scale))
    return cube


class Crystal3DStill(ThreeDScene):
    """静态预览：折叠后的完整晶体（27 个单元）。"""
    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=45 * DEGREES)
        n = 6; f = 2
        shells, centers = build_crystal(n)
        folded, Nf = fold3(shells, n, f)

        title = Text(f"3D Crystal (folded f={f}) — {Nf}³ = {Nf**3} cells vs {n}³ = {n**3}",
                     font_size=24, color=WHITE)
        title.to_corner(UL)
        self.add_fixed_in_frame_mobjects(title)

        voxels = VGroup()
        for d in sorted(folded):
            for (i, j, k, gid, boundary) in folded[d]:
                voxels.add(make_voxel(i, j, k, Nf, GRAIN_COLORS[gid % 4], boundary))

        cores = VGroup()
        for c in centers:
            s = Sphere(radius=0.14, fill_color=YELLOW_C, fill_opacity=1.0)
            s.move_to(voxel_pos(c[0] // f, c[1] // f, c[2] // f, Nf))
            cores.add(s)

        self.add(voxels, cores)
        self.begin_ambient_camera_rotation(rate=0.1)
        self.wait(6)
        self.stop_ambient_camera_rotation()


class Crystal3DGrowth(ThreeDScene):
    """完整叙事的 3D 生长：阶段字幕 + 逐层推进 + 晶界脉冲 + 多圈旋转 + 定格。"""
    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=40 * DEGREES)

        # ---- 标题与阶段字幕 ----
        title = Text("3D Crystal Growth — MCCM", font_size=32, color=WHITE)
        title.to_edge(UP)
        subtitle = Text("monotonicity + spatial partition + deterministic arbitration",
                        font_size=18, color=GREY_B)
        subtitle.next_to(title, DOWN, buff=0.12)
        self.add_fixed_in_frame_mobjects(title, subtitle)
        self.play(Write(title), FadeIn(subtitle, shift=UP * 0.1), run_time=1.5)
        self.wait(0.6)

        # 阶段提示（固定在画面左下）
        stage = Text("", font_size=20, color=YELLOW_C)
        stage.to_corner(DL)
        self.add_fixed_in_frame_mobjects(stage)

        # ---- 用更大网格：8³ → 折叠 f=2 → 4³ = 64 单元，shell 更多 ----
        n = 8; f = 2
        shells, centers = build_crystal(n)
        folded, Nf = fold3(shells, n, f)
        total_cells = n ** 3
        folded_cells = Nf ** 3

        # 阶段 1：晶核
        stage.become(Text("1. Nuclei appear", font_size=20, color=YELLOW_C).to_corner(DL))
        cores = VGroup()
        for c in centers:
            s = Sphere(radius=0.16, fill_color=YELLOW_C, fill_opacity=1.0)
            s.move_to(voxel_pos(c[0] // f, c[1] // f, c[2] // f, Nf))
            cores.add(s)
        self.play(LaggedStart(*[FadeIn(c, scale=0.3) for c in cores],
                              lag_ratio=0.25), run_time=1.8)
        self.wait(0.8)

        # 阶段 2：逐层生长（每层放慢）
        stage.become(Text("2. Grow: owner = argmin(distance, id)",
                          font_size=20, color=YELLOW_C).to_corner(DL))
        all_voxels = VGroup()
        shells_sorted = sorted(folded)
        for si, d in enumerate(shells_sorted):
            voxels_here = VGroup()
            for (i, j, k, gid, boundary) in folded[d]:
                voxels_here.add(make_voxel(i, j, k, Nf, GRAIN_COLORS[gid % 4], boundary))
            all_voxels.add(*voxels_here)
            self.play(LaggedStart(*[FadeIn(v, scale=0.5) for v in voxels_here],
                                  lag_ratio=0.12), run_time=1.1)
        self.wait(0.8)

        # 阶段 3：晶界高亮
        stage.become(Text("3. Grain boundaries (white edges)",
                          font_size=20, color=YELLOW_C).to_corner(DL))
        boundary_group = VGroup()
        for d in sorted(folded):
            for (i, j, k, gid, boundary) in folded[d]:
                if boundary:
                    boundary_group.add(make_voxel(i, j, k, Nf, GRAIN_COLORS[gid % 4], True))
        self.begin_ambient_camera_rotation(rate=0.12)
        if len(boundary_group) > 0:
            self.play(Indicate(boundary_group, scale_factor=1.25), run_time=1.8)
            self.play(Indicate(boundary_group, scale_factor=1.15), run_time=1.5)
        self.wait(1.0)

        # 阶段 4：旋转展示 + 折叠信息
        stage.become(Text(f"4. Folded f={f}: {total_cells} → {folded_cells} cells ({f**3}× less)",
                          font_size=20, color=YELLOW_C).to_corner(DL))
        self.wait(4.0)   # 让相机转过大半圈
        self.stop_ambient_camera_rotation()

        # 结尾：淡出字幕，定格晶体
        self.play(FadeOut(title), FadeOut(subtitle), FadeOut(stage), run_time=1.0)
        self.begin_ambient_camera_rotation(rate=0.06)
        self.wait(3.0)
        self.stop_ambient_camera_rotation()


class Crystal3DCompare(ThreeDScene):
    """对比：左边全精度(4³=64)，右边折叠(8³→4³=64 单元量级但对象少)。"""
    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=40 * DEGREES)

        left_label = Text("full 4³=64 cells", font_size=22, color=BLUE_C)
        left_label.to_edge(LEFT)
        right_label = Text("folded 8³→4³=64", font_size=22, color=YELLOW_C)
        right_label.to_edge(RIGHT)
        self.add_fixed_in_frame_mobjects(left_label, right_label)

        # 左：全精度 n=4
        shells4, centers4 = build_crystal(4)
        left = VGroup()
        for d in sorted(shells4):
            for (i, j, k, gid, boundary) in shells4[d]:
                v = make_voxel(i, j, k, 4, GRAIN_COLORS[gid % 4], boundary, scale=0.20)
                v.shift(LEFT * 1.6)
                left.add(v)

        # 右：n=8 折叠 f=2 → 4³
        shells8, centers8 = build_crystal(8)
        folded8, Nf8 = fold3(shells8, 8, 2)
        right = VGroup()
        for d in sorted(folded8):
            for (i, j, k, gid, boundary) in folded8[d]:
                v = make_voxel(i, j, k, Nf8, GRAIN_COLORS[gid % 4], boundary, scale=0.20)
                v.shift(RIGHT * 1.6)
                right.add(v)

        self.play(FadeIn(left, shift=UP * 0.1), run_time=0.8)
        self.play(FadeIn(right, shift=UP * 0.1), run_time=0.8)
        self.begin_ambient_camera_rotation(rate=0.1)
        self.wait(2)
        self.stop_ambient_camera_rotation()
