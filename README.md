# MCCM — 单调结晶并发模型

[English](README.en.md) | 中文

> Monotonic Crystal Concurrency Model — 把"结晶网络生长"抽象成一个**无锁、无协调、可收敛**的并发模型。

用一句话说清：**单调性 + 空间分区 + 确定性仲裁 = 一个带优先级的 grow-only 空间分区 CRDT**。
收敛性不是靠约定，而是从半格（semilattice）结构里推出。

## 核心设计

把每格状态编码成两个 grow-only 集合，透明度 `alpha` 降级为**渲染纯函数**（不进状态）：

```
σ(x) = (B(x), T(x))       B = 认领集合，T = 废弃标记（tombstone），都只增
owner(x) = argmin B(x)    确定性仲裁：距离优先，平局以晶粒 id 决胜
alpha(x, t) = f(t - t_fade)   单调递减的纯渲染函数
```

合并 `⊔` 就是集合并，天然满足交换律、结合律、幂等律。于是：

- 每个晶核 = 一个 worker，只写自己的空间区域（无共享写）
- 生长（点亮 0→1）与撤销（淡出 1→0）都是单调的 → **撤销不破坏收敛**
- 晶界仲裁是纯函数，各 worker 本地可算 → **无需锁、无需中央协调、无需时钟同步**

## 三条不变量

| 编号 | 不变量 | 保证来源 |
|---|---|---|
| I1 | 无重叠写 | 空间分区 + `argmin` |
| I2 | 单调 | B/T 只增，alpha 单向 |
| I3 | 确定性收敛 | `⊔` 满足 CRDT 三律 |

理论定位：这是 **CALM 定理**（单调程序恰好可无协调分布式实现）在"空间生长"问题上的一个特例；
机制上对应 2P-Set / LWW-Register，但用**几何标签 `(距离, id)`** 代替物理时间戳，因此不需要时钟同步。

## 目录结构

```
mccm/
├── LICENSE                     MIT 许可证
├── crystal_model.py            参考内核（状态、合并、仲裁）
├── crystal_robustness.py       抗负载干扰性实测
├── crystal_concurrency.py      并发加速比实测（线程池 / 进程池）
├── crystal_fade_undo.py        撤销语义对并发的影响（淡出 vs 硬删除）
├── julia/
│   ├── mccm_fast.jl            Julia 高性能实现（增量 owner + 单调剪枝 + lerp 预测）
│   ├── run_experiment.jl       正确性 / 加速比 / 剪枝 / lerp 实测
│   ├── fold_large.jl           折叠（降采样）正确性 + 内存/耗时（N=2000/4000）
│   ├── fold_kstar.jl           折叠后最优并行节点数 K* 扫描 + 折叠链
│   ├── lerp_predict_k.jl       用 lerp + 网络性质预测 K*
│   ├── growing_fold.jl         持续生长：折叠 vs 预测 K* 的长期表现
│   ├── adaptive_fold.jl        自适应折叠（亮处 / 暗处）
│   ├── transpose_reuse.jl      转置复用晶格：同构性与边界
│   ├── mccm_3d.jl              3D 体素网格：不变量 / 并行 / 折叠验证
│   ├── fold_limits.jl          折叠上限：数学 / 语义 / 信息三层边界
│   └── transpose_vs_fold.jl    转置(无损) vs 折叠(有损) 信息对比
├── docs/                       每份文档均有 .en.md 与 .zh-CN.md 中英双版
│   ├── OVERVIEW.zh-CN.md       探索总览（23 个追问 / 三条主线 / 决策指南）
│   ├── MODEL.zh-CN.md          完整形式化模型（定义 / 不变量 / 定理 / 边界 / 相关工作）
│   ├── FOLDING.zh-CN.md        折叠与 K* 实验发现
│   ├── GROWING.zh-CN.md        持续生长实验
│   ├── ADAPTIVE_FOLD.zh-CN.md  亮暗自适应折叠
│   ├── TRANSPOSE_REUSE.zh-CN.md 转置复用实验
│   ├── MCCM_3D.zh-CN.md        MCCM 能否用于 3D 生成
│   ├── FOLD_LIMITS.zh-CN.md    折叠的上限在哪
│   └── *.en.md                 上述九份文档的英文版
└── examples/
    ├── crystal_growth.py       Manim：枝晶 / 多晶 / 对照动画（2D）
    ├── crystal_3d.py           Manim：3D 体素结晶生长（折叠后渲染，省 8× 对象）
    └── lerp_discrete.py        离散线性插值（对照 C 的 `i/n` 采样）
```

## 复现

依赖：Python 3.11+，`numpy`。动画示例额外需要 `manim`。
Julia 版需要 Julia 1.9+（建议 `-t 8` 多线程）。

```bash
python crystal_model.py        # 验证三条不变量 + 失效边界
python crystal_robustness.py   # 抗负载干扰性（结果层 + 性能层）
python crystal_concurrency.py  # 并发加速比
python crystal_fade_undo.py    # 撤销语义对比

julia --startup-file=no -t 8 julia/run_experiment.jl
julia --startup-file=no -t 8 julia/fold_large.jl
julia --startup-file=no -t 8 julia/fold_kstar.jl
julia --startup-file=no -t 8 julia/lerp_predict_k.jl
julia --startup-file=no -t 8 julia/growing_fold.jl
julia --startup-file=no -t 8 julia/adaptive_fold.jl
julia --startup-file=no -t 8 julia/transpose_reuse.jl
julia --startup-file=no -t 8 julia/mccm_3d.jl
julia --startup-file=no -t 8 julia/fold_limits.jl
julia --startup-file=no -t 8 julia/transpose_vs_fold.jl

# 3D 动画（需从 manimations/ 目录运行）
manim -pql examples/crystal_3d.py Crystal3DStill
```

Julia 版利用结晶网络的单调性质做了三项优化（详见 `julia/mccm_fast.jl` 文件头）：

- **增量 owner**：`owner = argmin B` 随认领单调下降，写时一次比较即可维护，读 O(1)；
- **单调剪枝**：劣于当前 owner 的认领永不成为 owner，直接跳过（实测跳过约 66.7%）；
- **线性插值预测**：owner priority 是单调阶梯，`lerp` 外推比"保持不变"更接近真实下一值。

核心验证输出（摘要）：

```
[I3] 三种到达顺序（正序/逆序/乱序）终态一致: PASS
[CRDT 三律] 交换 ✓ 结合 ✓ 幂等 ✓
[I2] B只增 ✓ T只增 ✓ alpha单向 ✓
[结果层] 乱序到达 ✓ / 失败重放 ✓
```

## 主要结论

1. **结果层强抗干扰**：负载快慢、时序抖动、worker 失败重放都不改变终态（I3 的直接推论）。
2. **性能层无阻塞传播**：一个 worker 变慢时，无锁版本的其他 worker 完成时刻基本不变；有锁对照则被放大一个量级。
   注意：实测倍率有噪声，结论是**量级差异**（有锁放大远大于无锁），不是精确倍数。
3. **边界**：总时长仍受最慢 worker 约束（makespan 下限）；任意覆写 `A→B→A` 破坏 grow-only，必须回到全局协调。

## 可能的方向（尚未证实）

一个未经实验验证的猜想：这套"单调 + 无协调合并"的结构，或许与分布式/联邦训练中的状态聚合，
或"生长式"的可解释性视图有某种联系。目前没有任何相关实验，仅作记录，欢迎指正。

## 失效边界

- 任意位置覆写（改已定型元素的中间值）→ 破坏单调 → 需全局锁
- 任务粒度过细 → 并行开销 > 收益（Windows 进程池实测 0.4×）
- 需要真正"擦除"而非视觉淡出 → 引入脏矩形/回滚，单调前提崩塌

## 关于AI辅助的说明

本模型的核心思路、形式化定义、算法设计与结论由作者提出并审阅；
代码的编写、实验脚本的实现、文档撰写与配图整理过程中使用了 AI 助手（WorkBuddy AI）辅助。
所有实验结果均由作者在本地实际运行验证。这是一个探索性的study，不是经过同行评审的正式发表工作，
欢迎指正与讨论。

## 链接

- GitHub: https://github.com/zl764/mccm
- Gitee 镜像: https://gitee.com/z_1234987/mccm
- 探索总览: [`docs/OVERVIEW.zh-CN.md`](docs/OVERVIEW.zh-CN.md) · [English](docs/OVERVIEW.en.md)
- 形式化模型: [`docs/MODEL.zh-CN.md`](docs/MODEL.zh-CN.md) · [English](docs/MODEL.en.md)
- 折叠与 K\*: [`docs/FOLDING.zh-CN.md`](docs/FOLDING.zh-CN.md) · [English](docs/FOLDING.en.md)
- 持续生长: [`docs/GROWING.zh-CN.md`](docs/GROWING.zh-CN.md) · [English](docs/GROWING.en.md)
- 自适应折叠: [`docs/ADAPTIVE_FOLD.zh-CN.md`](docs/ADAPTIVE_FOLD.zh-CN.md) · [English](docs/ADAPTIVE_FOLD.en.md)
- 转置复用: [`docs/TRANSPOSE_REUSE.zh-CN.md`](docs/TRANSPOSE_REUSE.zh-CN.md) · [English](docs/TRANSPOSE_REUSE.en.md)
- 3D 生成: [`docs/MCCM_3D.zh-CN.md`](docs/MCCM_3D.zh-CN.md) · [English](docs/MCCM_3D.en.md)
- 折叠上限: [`docs/FOLD_LIMITS.zh-CN.md`](docs/FOLD_LIMITS.zh-CN.md) · [English](docs/FOLD_LIMITS.en.md)
- 转置 vs 折叠: [`docs/TRANSPOSE_VS_FOLD.zh-CN.md`](docs/TRANSPOSE_VS_FOLD.zh-CN.md) · [English](docs/TRANSPOSE_VS_FOLD.en.md)

## 许可证

MIT — 见 [LICENSE](LICENSE)。
