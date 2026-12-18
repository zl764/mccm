# 持续生长网络：折叠 + 预测 K* 的长期表现
# ============================================================================
# 场景（用户设想）：网络【不断生长】——每轮有新认领；网格长到阈值就折叠一次
#   (f×f → 1 格)，折叠后重新定 K（最优并行节点数），再继续长下一轮。
#
# 要验证的问题：持续生长下，"折叠 + 预测 K*" 是否显著优于其它策略？
#
# 策略对比（同样操作流、同样折叠时机，只差 K 怎么定）：
#   fixed        : 每轮固定 K = 核数
#   fullscan     : 每轮全扫 K=1..Kmax 取最优（成本 8×）
#   predict      : 每轮测 K=1 与 K=Kmax 两点 → lerp 外推 K*（成本 2 点）
#   calibrate    : 只标定一次（第一轮全扫），之后一直复用该 K（摊销→0）
#   nofold       : 不折叠（网格一直长），看成本/内存是否失控
#
# 额外测：K* 在持续生长下是否稳定（若稳定，一次标定就够 → 每轮预测是浪费）。
#
# 用法: julia --startup-file=no -t 8 growing_fold.jl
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

"折叠：GridOwn → GridOwn（单元 owner = 成员 owner 的 argmin）"
function fold_own(g::GridOwn, f::Int)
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

function make_ops(M::Int, K::Int, reps::Int=2)
    ops = Vector{Tuple{Int,Int,Tag}}()
    sizehint!(ops, M*M*reps)
    for i in 1:M, j in 1:M, r in 0:reps-1
        nid = (i + j + r) % K
        push!(ops, (i, j, (i + j + r, nid)))
    end
    return ops
end

"跑一次（预热一次，tries 次取最小）"
function time_k(ops, M::Int, K::Int; tries::Int=2)
    bk = bucket_k(ops, M, K)
    par_k(bk, M, K)
    return minimum([@elapsed par_k(bk, M, K) for _ in 1:tries])
end

"Amdahl 两点 lerp 外推 K*"
function lerp_predict_k(T1::Float64, TK::Float64, Kmax::Int)
    b = (T1 - TK*Kmax) / (1 - Kmax^2)
    a = T1 - b
    if b <= 0 || a <= 0
        return T1 <= TK ? 1 : Kmax
    end
    kstar = sqrt(a / b)
    return clamp(round(Int, kstar), 1, Kmax)
end

# ---------------------------------------------------------------------------
# 生长曲线：M 每轮 +grow，长到 >= thresh 就折叠(M ÷ f)
# ---------------------------------------------------------------------------
function growth_curve(; T::Int=30, M0::Int=400, grow::Int=24, thresh::Int=800,
                        f::Int=2, folding::Bool=true)
    Ms = Int[]
    m = M0
    for t in 1:T
        push!(Ms, m)
        m += grow
        if folding && m >= thresh
            m ÷= f
        end
    end
    return Ms
end

# ---------------------------------------------------------------------------
# 跑一个策略；返回 (总耗时, 每轮K, 每轮耗时向量)
# ---------------------------------------------------------------------------
function run_strategy(strategy::Symbol; T::Int=30, M0::Int=400, grow::Int=24,
                       thresh::Int=800, f::Int=2, folding::Bool=true, reps::Int=2)
    Ms = growth_curve(T=T, M0=M0, grow=grow, thresh=thresh, f=f, folding=folding)
    round_ops = [make_ops(M, 8, reps) for M in Ms]
    Kmax_global = nthreads()

    total = 0.0
    ks = Int[]
    ts_round = Float64[]
    calib_k = 0
    calib_cost = 0.0

    for t in 1:T
        M = Ms[t]; ops = round_ops[t]
        Km = min(Kmax_global, M)
        t_this = 0.0

        if strategy == :fixed
            K = Km
            t_this = time_k(ops, M, K)
        elseif strategy == :fullscan
            tscan = Float64[]
            for K in 1:Km
                push!(tscan, time_k(ops, M, K))
            end
            K = argmin(tscan)
            t_this = sum(tscan)          # 扫描成本就是全部 8 次
        elseif strategy == :predict
            T1 = time_k(ops, M, 1)
            TK = time_k(ops, M, Km)
            K = lerp_predict_k(T1, TK, Km)
            t_this = T1 + TK + time_k(ops, M, K)
        elseif strategy == :calibrate
            if calib_k == 0
                # 只标定一次
                tscan = Float64[]
                for K in 1:Km
                    push!(tscan, time_k(ops, M, K))
                end
                calib_k = argmin(tscan)
                calib_cost = sum(tscan)
                K = calib_k
                t_this = calib_cost
            else
                K = min(calib_k, Km)
                t_this = time_k(ops, M, K)
            end
        else
            error("unknown strategy")
        end

        push!(ks, K); push!(ts_round, t_this)
        total += t_this
    end
    return total, ks, ts_round, Ms
end

# ---------------------------------------------------------------------------
function main()
    println("=== 持续生长网络：折叠 + 预测 K* 的长期表现 ===")
    println("threads=", nthreads(), "  cores=", Sys.CPU_THREADS)
    println()

    # ---- 0) 生长曲线 ----
    Ms = growth_curve(T=30, M0=400, grow=24, thresh=800, f=2)
    println("--- 0) 生长曲线（T=30, M0=400, 每轮+24, >=800 折叠 f=2）---")
    println("  M 序列: ", Ms)
    println("  M 范围: ", minimum(Ms), " .. ", maximum(Ms),
            "  折叠次数: ", count(i -> i > 1 && Ms[i] < Ms[i-1], 1:length(Ms)))
    println()

    # ---- 1) K* 在持续生长下是否稳定 ----
    println("--- 1) K* 稳定性：对若干轮的网格各做一次全扫 ---")
    println("轮\tM\tK*\tbest_ms")
    round_ops = [make_ops(M, 8, 2) for M in Ms]
    kstars = Int[]
    for t in (1, 5, 10, 15, 20, 25, 30)
        M = Ms[t]; ops = round_ops[t]; Km = min(nthreads(), M)
        ts = [time_k(ops, M, K) for K in 1:Km]
        K = argmin(ts)
        push!(kstars, K)
        println("$t\t$M\t$K\t", round(minimum(ts)*1000; digits=1))
    end
    println("  K* 序列: ", kstars, "  (波动=", maximum(kstars) - minimum(kstars), ")")
    println()

    # ---- 2) 各策略总耗时 ----
    println("--- 2) 各策略总耗时（T=30 轮，同样生长/折叠时机）---")
    println("策略\t\t总耗时ms\t每轮平均ms")
    totals = Dict{Symbol,Float64}()
    for (name, sym) in (("固定K=核数", :fixed), ("全扫K*每轮", :fullscan),
                        ("lerp预测每轮", :predict), ("只标定一次", :calibrate))
        tot, ks, tr, _ = run_strategy(sym)
        totals[sym] = tot
        println("$name\t", round(tot*1000; digits=1), "\t\t",
                round(tot*1000/30; digits=2))
    end
    println()
    base = totals[:calibrate]
    for (name, sym) in (("固定", :fixed), ("全扫", :fullscan), ("预测", :predict))
        println("  $name 相对 只标定一次: ",
                round((totals[sym]/base - 1) * 100; digits=1), "%")
    end
    println()

    # ---- 3) 不折叠对照 ----
    println("--- 3) 不折叠对照（网格一直长，T=30）---")
    tf_nofold, _, tr_nf, Ms_nf = run_strategy(:fixed; folding=false)
    tf_fold, _, tr_f, Ms_f = run_strategy(:fixed; folding=true)
    println("  不折叠 M 范围: ", minimum(Ms_nf), " .. ", maximum(Ms_nf),
            "  总耗时 ", round(tf_nofold*1000; digits=1), " ms")
    println("  折叠   M 范围: ", minimum(Ms_f), " .. ", maximum(Ms_f),
            "  总耗时 ", round(tf_fold*1000; digits=1), " ms")
    println("  折叠省: ", round((1 - tf_fold/tf_nofold)*100; digits=1), "%",
            "  (末轮耗时: 不折叠 ", round(tr_nf[end]*1000; digits=1),
            " ms vs 折叠 ", round(tr_f[end]*1000; digits=1), " ms)")
    println()

    # ---- 3b) 长跑：T=100，看"不折叠"成本是否失控 ----
    println("--- 3b) 长跑对照 T=100（reps=1，看成本增长趋势）---")
    tf100, _, tr100, Ms100 = run_strategy(:fixed; T=100, M0=200, grow=16,
                                           thresh=800, f=2, folding=false, reps=1)
    tc100, _, trc100, Msc100 = run_strategy(:fixed; T=100, M0=200, grow=16,
                                             thresh=800, f=2, folding=true, reps=1)
    println("  不折叠 M: ", minimum(Ms100), "..", maximum(Ms100),
            "  总耗时 ", round(tf100*1000; digits=1), " ms")
    println("  折叠   M: ", minimum(Msc100), "..", maximum(Msc100),
            "  总耗时 ", round(tc100*1000; digits=1), " ms")
    println("  折叠省: ", round((1 - tc100/tf100)*100; digits=1), "%")
    println("  末轮耗时: 不折叠 ", round(tr100[end]*1000; digits=1),
            " ms vs 折叠 ", round(trc100[end]*1000; digits=1), " ms")
    println()

    # ---- 4) 正确性 ----
    println("--- 4) 正确性：不同 K 终态一致 ---")
    M = 800; ops = make_ops(M, 8, 2)
    ref = fp_own(seq_run(ops, M))
    ok = true
    for K in (1, 2, 3, 5, 8)
        ok &= fp_own(par_k(bucket_k(ops, M, K), M, K)) == ref
    end
    println("  各 K 终态一致: ", ok ? "PASS" : "FAIL")
end

main()
