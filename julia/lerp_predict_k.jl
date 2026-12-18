# 用线性插值 + 网络性质预测最优并行节点数 K*
# ============================================================================
# 上一轮结论：每轮全扫 K=1..8 的成本 ≈ 单轮耗时的 10 倍，不划算。
# 本轮：用 lerp（线性插值/外推）+ 网络自身性质，只采 2~3 个点就预测 K*。
#
# 一、网络性质（来自 MCCM 的单调性，不依赖调度）：
#   (1) 终态 owner 与 K 无关（owner=argmin 单调、确定性）→ 试任意 K 不改结果，
#       只改耗时 → 可放心用小 K 探路、大 K 收尾。
#   (2) 每格认领数 cnt 与 K 无关 → Σcnt 是网络自身的"工作量指纹" W，
#       与用几个线程无关。W 直接给出 T(1) 的量级。
#   (3) T(K) 曲线形状：加速比先陡升、在 K≈5~6 后饱和（宽 U 型谷底）。
#       → K* 的判据不是"最小值点"，而是"边际收益递减点"；且谷很宽，
#         预测值只要落在谷内，性能就接近最优。
#
# 二、预测器（Amdahl 两点 lerp 外推）：
#   T(K) ≈ a/K + b·K  （理想 ∝1/K + 并行开销 ∝K）
#   只测 K=1 和 K=Kmax 两点 → 解 a,b → 最小值点 K* = sqrt(a/b) → 夹到 [1,Kmax]
#   只需 2 个采样点（vs 全扫 8 个），成本 1/4。
#
# 三、验证：
#   1) 预测 K* vs 全扫真 K*：命中 + 性能代价（pred_ms/true_ms）
#   2) 折叠链总耗时：固定K=8 vs 全扫 vs lerp预测（含探测成本）
#   3) 正确性：预测 K 的终态 == 顺序基准
#
# 用法: julia --startup-file=no -t 8 lerp_predict_k.jl
using Base.Threads

include("mccm_fast.jl")

# ---------------------------------------------------------------------------
function bucket_k(claims, N::Int, K::Int)
    bk = [Vector{Tuple{Int,Int,Tag}}() for _ in 1:K]
    for (i, j, tag) in claims
        tid = min(K, (i - 1) * K ÷ N + 1)
        push!(bk[tid], (i, j, tag))
    end
    return bk
end

function par_k(bk, N::Int, K::Int)
    g = GridOwn(N)
    @threads :static for tid in 1:K
        for (i, j, tag) in bk[tid]
            claim_own!(g, i, j, tag)
        end
    end
    return g
end

function seq_run(claims, N::Int)
    g = GridOwn(N)
    for (i, j, tag) in claims
        claim_own!(g, i, j, tag)
    end
    return g
end

function fp_own(g::GridOwn)
    N = g.N
    out = Vector{Tuple{Tuple{Int,Int},Any}}()
    for j in 1:N, i in 1:N
        push!(out, ((i, j), owner_own(g, (j-1)*N+i)))
    end
    return out
end

function make_ops(M::Int, K::Int, reps::Int=3)
    ops = Vector{Tuple{Int,Int,Tag}}()
    sizehint!(ops, M*M*reps)
    for i in 1:M, j in 1:M, r in 0:reps-1
        nid = (i + j + r) % K
        push!(ops, (i, j, (i + j + r, nid)))
    end
    return ops
end

"网络自身的工作量指纹 W = Σ cnt（与 K 无关，来自单调性）"
workload(ops) = length(ops)

"测一个 K 的耗时：min 最稳（噪声是加性抖动，min 剥掉它）"
function time_k(ops, M::Int, K::Int; tries::Int=5)
    bk = bucket_k(ops, M, K)
    par_k(bk, M, K)  # 预热
    return minimum([@elapsed par_k(bk, M, K) for _ in 1:tries])
end

"全扫描：返回 (K*, best_t, times)"
function full_scan(ops, M::Int; tries::Int=5)
    Kmax = min(nthreads(), M)
    ts = Float64[]
    for K in 1:Kmax
        push!(ts, time_k(ops, M, K; tries=tries))
    end
    i = argmin(ts)
    return i, ts[i], ts
end

# ---------------------------------------------------------------------------
# 预测器：Amdahl 两点 lerp 外推
#   T(K) = a/K + b·K ，由 (1,T1),(Kmax,TK) 解 a,b
#   K* = sqrt(a/b)（T 的最小值点）
# ---------------------------------------------------------------------------
function lerp_predict_k(T1::Float64, TK::Float64, Kmax::Int)
    b = (T1*1 - TK*Kmax) / (1 - Kmax^2)
    a = T1 - b
    if b <= 0 || a <= 0
        return T1 <= TK ? 1 : Kmax   # 退化：非 U 型 → 取端点
    end
    kstar = sqrt(a / b)
    return clamp(round(Int, kstar), 1, Kmax)
end

"预测 K*：只测 K=1 和 K=Kmax 两点"
function predict_k(ops, M::Int; tries::Int=5)
    Kmax = min(nthreads(), M)
    T1 = time_k(ops, M, 1; tries=tries)
    TK = time_k(ops, M, Kmax; tries=tries)
    return lerp_predict_k(T1, TK, Kmax), T1, TK
end

# ---------------------------------------------------------------------------
function main()
    println("=== 用 lerp + 网络性质预测最优并行节点数 K* ===")
    println("threads=", nthreads(), "  cores=", Sys.CPU_THREADS)
    println()

    println("--- 0) 网络工作量指纹 W=Σcnt（与 K 无关，来自单调性）---")
    for M in (400, 800, 1600)
        println("  M=$M: W=", workload(make_ops(M, 8, 3)))
    end
    println()

    println("--- 1) 预测 K* vs 全扫描真 K*（每K测5次取最小）---")
    println("M\tK*_true\tK*_pred\ttrue_ms\tpred_ms\t代价%")
    for M in (400, 800, 1600, 3200)
        ops = make_ops(M, 8, 3)
        kt, tt, ts = full_scan(ops, M)
        kp, T1, TK = predict_k(ops, M)
        tp = time_k(ops, M, kp)
        cost = (tp/tt - 1) * 100
        println("$M\t$kt\t$kp\t", round(tt*1000; digits=1), "\t",
                round(tp*1000; digits=1), "\t", round(cost; digits=1))
    end
    println()

    println("--- 2) 折叠链总耗时：固定K=8 vs 全扫 vs lerp预测（含探测成本）---")
    Ms = Int[]; m = 1600
    while m >= 200; push!(Ms, m); m ÷= 2; end
    println("网格尺寸: ", Ms)
    round_ops = [make_ops(M, 8, 3) for M in Ms]

    # 统一口径：每轮"跑一次"的耗时（tries=1，预热一次）
    function once(ops, M, K)
        bk = bucket_k(ops, M, K)
        par_k(bk, M, K)               # 预热
        return @elapsed par_k(bk, M, K)
    end

    tot_fixed = sum(once(round_ops[i], Ms[i], 8) for i in 1:length(Ms))
    tot_scan = sum(sum(once(round_ops[i], Ms[i], K) for K in 1:8) for i in 1:length(Ms))

    tot_pred = 0.0; kp_list = Int[]
    for i in 1:length(Ms)
        M = Ms[i]; ops = round_ops[i]; Kmax = min(nthreads(), M)
        T1 = once(ops, M, 1); TK = once(ops, M, Kmax)
        kp = lerp_predict_k(T1, TK, Kmax)
        push!(kp_list, kp)
        tot_pred += T1 + TK + once(ops, M, kp)
    end
    println("  固定 K=8 : ", round(tot_fixed*1000; digits=1), " ms  (每轮1次)")
    println("  全扫 K*  : ", round(tot_scan*1000; digits=1), " ms  (每轮8次)")
    println("  lerp预测 : ", round(tot_pred*1000; digits=1), " ms  (每轮3次)  K*序列=", kp_list)
    println("  预测 vs 全扫: 省 ", round((1 - tot_pred/tot_scan)*100; digits=1), "%")
    println("  预测 vs 固定: 省 ", round((1 - tot_pred/tot_fixed)*100; digits=1), "%")
    println()

    println("--- 3) 正确性：预测 K 的终态 == 顺序基准 ---")
    M = 800; ops = make_ops(M, 8, 3)
    ref = fp_own(seq_run(ops, M))
    ok = true
    for K in (1, 2, 3, 5, 8)
        ok &= fp_own(par_k(bucket_k(ops, M, K), M, K)) == ref
    end
    println("  各 K 终态一致: ", ok ? "PASS" : "FAIL")
end

main()
