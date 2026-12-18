# 转置后复用晶格 — 可行性与边界
# ============================================================================
# 用户想法：折叠/一轮生长后，不新开网格，而是把晶格【转置】(i,j ↔ j,i) 后复用。
#
# 理论依据：MCCM 的 owner=argmin(B)，标签是几何量 (距离, id)。转置是等距变换，
#   距离结构不变 → 转置是同构：在转置网格上跑转置后的操作 == 原结果的转置（已验证 PASS）。
#
# 核心问题：复用意味着【保留历史 owner】（不是清空）。这些历史状态转置后会落到新位置：
#   - 若历史 owner 的 priority 比新认领更优 → argmin 让它赢 → "幽灵占位"（污染）
#   - 若新认领 priority 更优（正常生长，later 更优）→ 自动覆盖 → 无损
#
# 验证：
#   1) 同构性：转置网格 + 转置操作 == 原结果的转置
#   2) 正常生长：转置复用 vs 清空重开 → 终态是否相同
#   3) 对抗场景：历史极优 owner → 幽灵占位的条件和规模
#   4) 转置 + 折叠：折叠后再转置复用，是否仍同构/省内存
#
# 用法: julia --startup-file=no -t 8 transpose_reuse.jl
using Base.Threads

include("mccm_fast.jl")

"转置 GridOwn：(i,j) ↔ (j,i)，全部字段一起搬"
function transpose_grid(g::GridOwn)
    N = g.N; out = GridOwn(N)
    for j in 1:N, i in 1:N
        k = (j-1)*N+i; k2 = (i-1)*N+j
        out.op[k2] = g.op[k]; out.oi[k2] = g.oi[k]; out.cnt[k2] = g.cnt[k]
    end
    return out
end

"转置操作坐标"
transpose_ops(ops) = [(j, i, tag) for (i, j, tag) in ops]

function fp(g::GridOwn)
    N = g.N
    return [((i, j), owner_own(g, (j-1)*N+i)) for j in 1:N for i in 1:N]
end

"折叠：GridOwn → GridOwn(单元 owner = 成员 argmin)"
function fold_own(g::GridOwn, f::Int)
    Nf = g.N ÷ f; out = GridOwn(Nf); N = g.N
    for j in 1:N, i in 1:N
        o = owner_own(g, (j-1)*N+i)
        o === nothing && continue
        ui = (i-1)÷f+1; uj = (j-1)÷f+1; uk = (uj-1)*Nf+ui
        @inbounds begin
            out.cnt[uk] += 1
            if o[1] < out.op[uk] || (o[1] == out.op[uk] && o[2] < out.oi[uk])
                out.op[uk] = o[1]; out.oi[uk] = o[2]
            end
        end
    end
    return out
end

"统计两个 fingerprint 不同的格数"
function ndiff(a, b)
    count(t -> a[t][2] != b[t][2], 1:length(a))
end

function main()
    println("=== 转置后复用晶格：可行性与边界 ===")
    println("threads=", nthreads())
    println()

    # ---- 1) 同构性 ----
    println("--- 1) 同构性：转置网格 + 转置操作 == 原结果的转置 ---")
    N = 24
    ops = make_claims(N, 8, 3)
    g_direct = run_sequential(ops, N)          # 直接跑
    g_empty_t = transpose_grid(GridOwn(N))     # 空网格转置（还是空）
    g_trans = run_sequential(transpose_ops(ops), N)  # 转置网格上跑转置操作
    g_direct_t = transpose_grid(g_direct)      # 原结果的转置
    same = fp(g_trans) == fp(g_direct_t)
    println("  同构 PASS: ", same ? "PASS" : "FAIL")
    println()

    # ---- 2) 正常生长：转置复用 vs 清空重开 ----
    println("--- 2) 正常生长（新认领 priority 更优）：转置复用 vs 清空重开 ---")
    N = 40
    ops1 = [(i, j, (i+j+r, (i+j+r)%8)) for i in 1:N÷2 for j in 1:N÷2 for r in 0:2]
    ops2 = [(i, j, (i+j+r+5, (i+j+r+5)%8)) for i in N÷2+1:N for j in N÷2+1:N for r in 0:2]

    # 清空重开
    ga = GridOwn(N)
    for (i,j,t) in ops1; claim_own!(ga,i,j,t); end
    for (i,j,t) in ops2; claim_own!(ga,i,j,t); end
    # 转置复用
    g1 = GridOwn(N)
    for (i,j,t) in ops1; claim_own!(g1,i,j,t); end
    gb = transpose_grid(g1)
    for (i,j,t) in transpose_ops(ops2); claim_own!(gb,i,j,t); end
    gb_back = transpose_grid(gb)
    d = ndiff(fp(ga), fp(gb_back))
    println("  不同格数 = $d / $(N*N)  → ", d == 0 ? "PASS(无损)" : "DIFF")
    println()

    # ---- 3) 对抗：历史极优 owner 的幽灵占位 ----
    println("--- 3) 对抗场景：历史极优 owner(priority=1) 转置后落到新区域 ---")
    N = 40
    g1 = GridOwn(N)
    for i in 1:N÷2, j in 1:N÷2
        claim_own!(g1, i, j, (1, 99))   # 极优历史 owner
    end
    ops2 = [(i, j, (60, 1)) for i in N÷2+1:N for j in N÷2+1:N]  # 新认领 priority=60
    ga = GridOwn(N)
    for (i,j,t) in ops2; claim_own!(ga,i,j,t); end
    gb = transpose_grid(g1)
    for (i,j,t) in transpose_ops(ops2); claim_own!(gb,i,j,t); end
    gb_back = transpose_grid(gb)
    d = ndiff(fp(ga), fp(gb_back))
    println("  不同格数 = $d / $(N*N)  → ", d == 0 ? "PASS" : "FAIL(幽灵占位)")
    # 统计幽灵 owner 分布
    ghosts = 0
    for j in 1:N, i in 1:N
        o = owner_own(gb_back, (j-1)*N+i)
        o !== nothing && o == (1, 99) && (ghosts += 1)
    end
    println("  幽灵 owner(id=99) 占格数 = $ghosts")
    println()

    # ---- 4) 转置 + 折叠：折叠后转置复用是否仍同构 ----
    println("--- 4) 折叠后转置复用：与直接折叠+映射 比较 ---")
    N = 80; f = 2
    ops = make_claims(N, 8, 3)
    g = run_sequential(ops, N)
    # 路线A：先折叠，再转置
    gf = fold_own(g, f)
    gf_t = transpose_grid(gf)
    # 路线B：先转置，再折叠
    g_t = transpose_grid(g)
    gf2 = fold_own(g_t, f)
    println("  先折后转 == 先转后折: ", fp(gf_t) == fp(gf2) ? "PASS" : "FAIL")
    println("  (说明: 转置与折叠可交换 → 转置复用可与折叠自由组合)")
    println()

    # ---- 5) 转置的成本 ----
    println("--- 5) 转置成本 vs 新开网格 ---")
    N = 800
    g = run_sequential(make_claims(N, 8, 3), N)
    # 新开 GridOwn
    t_new = @elapsed for _ in 1:5; GridOwn(N); end
    # 转置
    t_tp = @elapsed for _ in 1:5; transpose_grid(g); end
    println("  新开 GridOwn(N=$N): ", round(t_new/5*1000; digits=3), " ms/次")
    println("  转置 GridOwn(N=$N): ", round(t_tp/5*1000; digits=3), " ms/次")
    println("  转置/新开 = ", round(t_tp/t_new; digits=2), "×")
end

main()
