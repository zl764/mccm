"""线性插值的"正确"离散实现 —— 对照用户给出的 C 代码。

C 参考:
    int n = 5;
    for (int i = 0; i <= n; ++i) {
        printf("%f\\n", (float)i/n);
    }

两个关键点：
  1. i <= n   —— 采样 n+1 个点，端点 t=1 必须取到（否则最后一段永远差一点）
  2. (float)i/n —— C 里 i/n 是整数除法会截断，必须转浮点

之前 crystal_growth.py 用 ValueTracker 的连续 t（实测 15fps 下恰好采到
0, 1/15, ..., 1.0），数值上等价，但"步数"是隐式的、由帧率决定。
这里改成显式离散步：用整数计数器 step: 0→n，updater 里 i = int(step)，
t = i/n —— 严格对应 C 的 for 循环，步数与帧率解耦。
"""

import math
import numpy as np
from manim import *

config.background_color = "#0E1220"


def lerp(a, b, t):
    """线性插值：a、b 为三维向量，t ∈ [0,1]。"""
    return a + (b - a) * t


def lerp_samples(a, b, n):
    """严格对照 C 的 for(i=0;i<=n;++i) (float)i/n —— 返回 n+1 个采样点。"""
    return [lerp(a, b, i / n) for i in range(n + 1)]  # Python3 的 / 天然是浮点除


def discrete_updater(start, end, step, n, width=None):
    """生成 updater：i = int(step)，t = i/n，tip = lerp(start, end, t)。

    step 从 0 连续走到 n；int() 把它离散成 n+1 个整数格点，正是 C 循环的 i。
    """
    def upd(m):
        i = min(n, max(0, int(round(step.get_value()))))
        t = i / n
        tip = lerp(start, end, t)
        if np.linalg.norm(tip - start) < 1e-9:
            m.set_points_as_corners([start, start + np.array([1e-6, 0, 0])])
        else:
            m.set_points_as_corners([start, tip])
    return upd


# ---------------------------------------------------------------- 场景
class DiscreteLerpDemo(Scene):
    """一条线段按 n 步离散插值生长：t_i = i/n, i=0..n。"""

    N = 10
    RUN_TIME = 3.0
    START = np.array([-5.0, 0.6, 0.0])
    END = np.array([5.0, 0.6, 0.0])

    def construct(self):
        n = self.N
        title = Text("Discrete linear interpolation:  t = i / n,  i = 0..%d" % n,
                     font_size=24, color=WHITE, weight=BOLD).to_edge(UP, buff=0.4)
        note = Text("n+1 个采样点 · 端点 t=1 必达 · 浮点归一化",
                    font_size=16, color="#8FA3C8").next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(note, shift=UP * 0.12), run_time=1.0)

        # 刻度点：对照 printf 打印出来的每个 (float)i/n
        dots = VGroup(*[Dot(c, radius=0.05, color="#3A4661") for c in
                        lerp_samples(self.START, self.END, n)])
        self.play(FadeIn(dots), run_time=0.4)

        step = ValueTracker(0.0)
        line = VMobject(color=TEAL_C, stroke_width=4)
        line.add_updater(discrete_updater(self.START, self.END, step, n))
        head = Dot(color=WHITE, radius=0.07)

        def head_upd(m, step=step, n=n):
            i = min(n, max(0, int(round(step.get_value()))))
            m.move_to(lerp(self.START, self.END, i / n))

        head.add_updater(head_upd)
        self.add(line, head)

        self.play(step.animate.set_value(float(n)), run_time=self.RUN_TIME,
                  rate_func=linear)
        line.clear_updaters()
        head.clear_updaters()

        # 终点验证：显示 t=1.0 恰好落在 END
        end_mark = Dot(self.END, radius=0.11, color=RED_C)
        end_label = Text("t = 1.0  (i=n)", font_size=16, color=RED_C) \
            .next_to(self.END, DOWN, buff=0.25)
        self.play(FadeIn(end_mark), FadeIn(end_label, shift=UP * 0.1), run_time=0.5)
        self.wait(0.6)


class DiscreteLerpDendrite(Scene):
    """用离散 i/n 步驱动枝晶生长：每轮所有当前层同时前进 t=i/n。"""

    N = 12
    DEPTH = 3
    SEG_LEN = 0.82
    SHRINK = 0.68
    ROUND_TIME = 0.55

    def construct(self):
        title = Text("Discrete lerp · dendrite (t = i / %d)" % self.N,
                     font_size=25, color=WHITE, weight=BOLD).to_edge(UP, buff=0.35)
        note = Text("每轮 t=i/n，n+1 步走完整条枝；端点必达",
                    font_size=16, color="#8FA3C8").next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(note, shift=UP * 0.12), run_time=1.0)

        center = np.array([0.0, -0.15, 0.0])
        segs = []
        palette = color_gradient([BLUE_C, TEAL_C, GREEN_C, YELLOW_C, RED_C],
                                 self.DEPTH + 1)

        def branch(origin, direction, length, level):
            end = origin + direction * length
            segs.append((origin.copy(), end.copy(), level))
            if level >= self.DEPTH or length < 0.05:
                return
            branch(end, direction, length * self.SHRINK, level + 1)
            for sign in (+1, -1):
                ang = sign * math.pi / 3
                c, s = math.cos(ang), math.sin(ang)
                d = np.array([c * direction[0] - s * direction[1],
                              s * direction[0] + c * direction[1], 0.0])
                branch(end, d, length * self.SHRINK * 0.78, level + 1)

        for k in range(6):
            ang = k * 2 * math.pi / 6
            d = np.array([math.cos(ang), math.sin(ang), 0.0])
            branch(center.copy(), d, self.SEG_LEN, 0)

        by_level = {}
        for s, e, lv in segs:
            by_level.setdefault(lv, []).append((s, e))

        nucleus = Dot(center, radius=0.09, color=WHITE)
        self.play(FadeIn(nucleus), run_time=0.3)

        # 每层：一个整数 step 计数器 0→N，updater 里 i=int(step)，t=i/N
        for level in sorted(by_level):
            step = ValueTracker(0.0)
            lines = []
            for s, e in by_level[level]:
                ln = VMobject(color=palette[level],
                              stroke_width=max(0.9, 2.6 - 0.35 * level))
                ln.add_updater(discrete_updater(s, e, step, self.N))
                lines.append(ln)
            self.add(*lines)
            self.play(step.animate.set_value(float(self.N)),
                      run_time=self.ROUND_TIME, rate_func=linear)
            for ln in lines:
                ln.clear_updaters()

        self.wait(0.5)
