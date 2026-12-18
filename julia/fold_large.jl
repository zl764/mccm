# 大规模折叠实验：网络太大时整体折叠一次，然后继续工作
# 复用 mccm_fast.jl 的扁平增量 owner 语义（GridOwn），把规模推到 N=2000。
#
# 折叠语义（与 Python 版 fold_continue_probe.py 一致）：
#   f×f 个格点 → 一个折叠单元 (i÷f, j÷f)，单元 owner = 成员 owner 的 argmin。
#   折叠后，后续所有操作都映射到折叠坐标 (i÷f, j÷f)。
#
# 验证（大规模）：
#   1) 一致性：折叠单元 owner == 该单元内所有成员格 owner 的 argmin
#   2) 同态：中途折叠 == 全部操作预先映射到折叠坐标后跑
#   3) 结合律：折叠两次 (f=2,f=2) == 直接 f=4
#   4) 内存：N² 格 → (N/f)² 格，降 f² 倍
#   5) 耗时：折叠后的网格比不折叠快多少（同样操作流）
#
# 用法: julia --startup-file=no -t 8 fold_large.jl
using Base.Threads

include("mccm_fast.jl")

const MAXB = 4

# ---------------------------------------------------------------------------
# 全精度网格：每格存 B 的若干槽位（MAXB 个），用于和折叠结果精确对比
# ---------------------------------------------------------------------------
struct GridFull
    N::Int
    Bp::Matrix{Int32}   # [N*N, MAXB] priority
    Bi::Matrix{Int32}   # [N*N, MAXB] id
    cnt::Vector{Int8}
end
GridFull(N::Int) = GridFull(N, zeros(Int32, N*N, MAXB), zeros(Int32, N*N, MAXB), zeros(Int8, N*N))

@inline function claim_full!(g::GridFull, i::Int, j::Int, tag::Tag)
    @inbounds begin
        k = (j - 1) * g.N + i
        c = g.cnt[k]
        c < MAXB || return
        g.cnt[k] = c + 1
        g.Bp[k, c+1] = Int32(tag[1])
        g.Bi[k, c+1] = Int32(tag[2])
    end
end

@inline function owner_full(g::GridFull, k::Int)
    @inbounds begin
        c = g.cnt[k]
        c == 0 && return nothing
        bp = g.Bp[k,1]; bi = g.Bi[k,1]
        for s in 2:c
            p = g.Bp[k,s]; id = g.Bi[k,s]
            if p < bp || (p == bp && id < bi); bp = p; bi = id; end
        end
        return (bp, bi)
    end
end

# ---------------------------------------------------------------------------
# 折叠：把全精度网格缩成折叠网格（单元 owner = 成员 owner 的 argmin）
# ---------------------------------------------------------------------------
function fold_grid(g::GridFull, f::Int)
    Nf = g.N ÷ f
    out = GridOwn(Nf)
    N = g.N
    for j in 1:N, i in 1:N
        k = (j - 1) * N + i
        o = owner_full(g, k)
        o === nothing && continue
        ui = (i - 1) ÷ f + 1
        uj = (j - 1) ÷ f + 1
        uk = (uj - 1) * Nf + ui
        p, id = o
        @inbounds begin
            out.cnt[uk] += 1
            if p < out.op[uk] || (p == out.op[uk] && id < out.oi[uk])
                out.op[uk] = p
                out.oi[uk] = id
            end
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# 构造操作流：N×N 网格，每格 reps 个节点认领（真实竞争）
# ---------------------------------------------------------------------------
function make_ops(N::Int, K::Int, reps::Int=3)
    ops = Vector{Tuple{Int,Int,Tag}}()
    sizehint!(ops, N*N*reps)
    for i in 1:N, j in 1:N, r in 0:reps-1
        nid = (i + j + r) % K
        push!(ops, (i, j, (i + j + r, nid)))
    end
    return ops
end

"把 ops 全部映射到折叠坐标"
function map_ops(ops, f::Int)
    out = Vector{Tuple{Int,Int,Tag}}()
    for (i, j, tag) in ops
        push!(out, ((i - 1) ÷ f + 1, (j - 1) ÷ f + 1, tag))
    end
    return out
end

"按 ops 顺序跑到全精度网格"
function run_full(ops, N::Int)
    g = GridFull(N)
    for (i, j, tag) in ops
        claim_full!(g, i, j, tag)
    end
    return g
end

"按 ops 顺序跑到折叠后的 GridOwn（坐标已映射）"
function run_own(ops, N::Int)
    g = GridOwn(N)
    for (i, j, tag) in ops
        claim_own!(g, i, j, tag)
    end
    return g
end

function owner_map_own(g::GridOwn)
    d = Dict{Tuple{Int,Int}, Any}()
    for j in 1:g.N, i in 1:g.N
        k = (j - 1) * g.N + i
        o = owner_own(g, k)
        if o !== nothing
            d[(i, j)] = o
        end
    end
    return d
end

function owner_map_full(g::GridFull)
    d = Dict{Tuple{Int,Int}, Any}()
    for j in 1:g.N, i in 1:g.N
        k = (j - 1) * g.N + i
        o = owner_full(g, k)
        if o !== nothing
            d[(i, j)] = o
        end
    end
    return d
end

# 对已经是折叠态（GridOwn）的网格再折叠一层：单元 owner = 成员 owner 的 argmin
function fold_grid(g::GridOwn, f::Int)
    Nf = g.N ÷ f
    out = GridOwn(Nf)
    N = g.N
    for j in 1:N, i in 1:N
        k = (j - 1) * N + i
        o = owner_own(g, k)
        o === nothing && continue
        ui = (i - 1) ÷ f + 1
        uj = (j - 1) ÷ f + 1
        uk = (uj - 1) * Nf + ui
        p, id = o
        @inbounds begin
            out.cnt[uk] += 1
            if p < out.op[uk] || (p == out.op[uk] && id < out.oi[uk])
                out.op[uk] = p
                out.oi[uk] = id
            end
        end
    end
    return out
end

# ---------------------------------------------------------------------------
function main()
    println("=== 大规模折叠实验 ===")
    println("threads=", nthreads())
    println()

    # ---- 正确性：N=2000, f=2/3/4 ----
    N = 2000
    println("--- 正确性验证（N=$N）---")
    ops = make_ops(N, 8, 3)
    println("操作数=", length(ops), "  全精度网格=", N*N, " 格")
    t0 = @elapsed gfull = run_full(ops, N)
    println("全精度构建耗时: ", round(t0*1000; digits=1), " ms")

    for f in (2, 3, 4)
        gf = fold_grid(gfull, f)                 # 折叠（成员 owner argmin）
        mapped = map_ops(ops, f)                 # 全部映射到折叠坐标
        gmap = run_own(mapped, N ÷ f)            # 直接映射后跑
        # 一致性：折叠网格 owner == 映射后跑的 owner
        same = owner_map_own(gf) == owner_map_own(gmap)
        println("f=$f: 折叠后 == 全部映射后跑: ", same ? "PASS" : "FAIL",
                "  (折叠后格数=", (N÷f)^2, ")")
    end

    # ---- 结合律：折叠两次 == 直接 f=4 ----
    println()
    println("--- 结合律（N=$N）---")
    f2 = fold_grid(fold_grid(gfull, 2), 2)
    f4 = fold_grid(gfull, 4)
    println("折叠两次(f=2,f=2) == 直接 f=4: ",
            owner_map_own(f2) == owner_map_own(f4) ? "PASS" : "FAIL")

    # ---- 内存：格数下降 ----
    println()
    println("--- 内存效果（N=$N 全精度 ", N*N, " 格）---")
    for f in (2, 3, 4)
        nf = (N ÷ f)^2
        println("  f=$f: ", nf, " 格  (降 ", round(N*N / nf; digits=1), "×)")
    end

    # ---- 耗时：折叠后 vs 不折叠（同样操作流，各自跑完）----
    println()
    println("--- 耗时对比（N=$(N)，全精度 vs 折叠后）---")
    for f in (2, 3, 4)
        mapped = map_ops(ops, f)
        Nf = N ÷ f
        run_own(mapped, Nf)  # 预热
        t_fold = minimum(@elapsed(run_own(mapped, Nf)) for _ in 1:3)
        t_full = minimum(@elapsed(run_full(ops, N)) for _ in 1:3)
        println("  f=$f: 全精度 ", round(t_full*1000; digits=1),
                " ms  → 折叠后 ", round(t_fold*1000; digits=1),
                " ms  (快 ", round(t_full / t_fold; digits=1), "×)")
    end

    # ---- 更大规模：N=4000，看趋势是否延续 ----
    println()
    println("--- 更大规模 N=4000（1600 万格）---")
    N2 = 4000
    ops2 = make_ops(N2, 8, 3)
    t0 = @elapsed run_full(ops2, N2)
    println("操作数=", length(ops2), "  全精度构建耗时 ", round(t0*1000; digits=1), " ms")
    for f in (2, 4)
        mapped = map_ops(ops2, f)
        Nf = N2 ÷ f
        run_own(mapped, Nf)  # 预热
        t_fold = minimum(@elapsed(run_own(mapped, Nf)) for _ in 1:3)
        t_full = minimum(@elapsed(run_full(ops2, N2)) for _ in 1:3)
        println("  f=$f: 全精度 ", round(t_full*1000; digits=1),
                " ms  → 折叠后 ", round(t_fold*1000; digits=1),
                " ms  (快 ", round(t_full / t_fold; digits=1), "×)")
    end
end

main()
