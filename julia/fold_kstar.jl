# 每次折叠后重新求最优并行节点数 K（稳健版：中位数）
# 场景：大网络分多轮推进；每当网格太大就整体折叠一次(f×f → 1 格)，
#       折叠后重新选最优并行节点数 K 再启动下一轮。
# K = 参与并行写的线程数。折叠后网格从 M² → (M/f)²，工作量骤减 f² 倍。
#
# 用法: julia --startup-file=no -t 8 fold_kstar.jl
using Base.Threads

include("mccm_fast.jl")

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

"中位数（避免单次 GC/调度抖动）"
function median(xs)
    s = sort(xs)
    n = length(s)
    n == 0 && return NaN
    return isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2
end

"对给定网格尺寸 M，扫 K=1..nthreads 返回 (K*, 中位耗时, 各K中位耗时)"
function scan_kstar(M::Int; reps::Int=3, tries::Int=7)
    ops = make_ops(M, 8, reps)
    times = Float64[]
    best_t = Inf; best_k = 1
    for K in 1:nthreads()
        K > M && break
        bk = bucket_k(ops, M, K)
        par_k(bk, M, K)  # 预热
        ts = Float64[]
        for _ in 1:tries
            push!(ts, @elapsed par_k(bk, M, K))
        end
        t = median(ts)
        push!(times, t)
        if t < best_t
            best_t = t; best_k = K
        end
    end
    return best_k, best_t, times
end

function main()
    println("=== 每次折叠后重新选最优并行节点数 K（中位数稳健版）===")
    println("threads=", nthreads(), "  cores=", Sys.CPU_THREADS)
    println()

    # ---- 1) 单轮 K* 随网格尺寸 M 的变化 ----
    println("--- 1) K* 随网格尺寸 M 的扫描（K=1..", nthreads(), "，每K测7次取中位）---")
    println("M\tK*\tbest_ms\t各K耗时(ms)")
    for M in (200, 400, 800, 1600, 3200)
        Ks, tbest, times = scan_kstar(M)
        s = join([string(round(x*1000; digits=2)) for x in times], " ")
        println("$M\t$Ks\t", round(tbest*1000; digits=2), "\t", s)
    end
    println()

    # ---- 2) 折叠链模拟 ----
    println("--- 2) 折叠链模拟（每轮 f=2，网格 M → M/2）---")
    M0 = 3200
    Ms = Int[]
    m = M0
    while m >= 200
        push!(Ms, m); m ÷= 2
    end
    println("折叠链网格尺寸: ", Ms)
    round_ops = [make_ops(M, 8, 3) for M in Ms]

    println("\n固定 K=", nthreads(), ":")
    tot_fixed = 0.0
    for (idx, M) in enumerate(Ms)
        ops = round_ops[idx]
        bk = bucket_k(ops, M, nthreads())
        par_k(bk, M, nthreads())
        t = median([@elapsed par_k(bk, M, nthreads()) for _ in 1:7])
        tot_fixed += t
        println("  轮$idx M=$M: ", round(t*1000; digits=2), " ms")
    end
    println("  合计: ", round(tot_fixed*1000; digits=2), " ms")

    println("\n每轮重新选 K*:")
    tot_dyn = 0.0
    chosen = Int[]
    for (idx, M) in enumerate(Ms)
        ops = round_ops[idx]
        best_t = Inf; best_k = 1
        for K in 1:nthreads()
            K > M && break
            bk = bucket_k(ops, M, K)
            par_k(bk, M, K)
            t = median([@elapsed par_k(bk, M, K) for _ in 1:7])
            if t < best_t; best_t = t; best_k = K; end
        end
        push!(chosen, best_k)
        tot_dyn += best_t
        println("  轮$idx M=$M: K*=$best_k  ", round(best_t*1000; digits=2), " ms")
    end
    println("  合计: ", round(tot_dyn*1000; digits=2), " ms")
    println("  每轮 K* 序列: ", chosen)
    println("  动态 vs 固定: ", round(tot_dyn*1000; digits=2), " vs ",
            round(tot_fixed*1000; digits=2), " ms (省 ",
            round((1 - tot_dyn/tot_fixed)*100; digits=1), "%)")
    println()

    # ---- 3) 正确性 ----
    println("--- 3) 正确性：重选 K 不破坏确定性 ---")
    M = 800
    ops = make_ops(M, 8, 3)
    ref = fp_own(seq_run(ops, M))
    allok = true
    for K in (1, 2, 4, 8)
        K > M && continue
        bk = bucket_k(ops, M, K)
        ok = fp_own(par_k(bk, M, K)) == ref
        println("  K=$K 并行终态 == 顺序: ", ok ? "PASS" : "FAIL")
        allok &= ok
    end
    println("  全部 K 终态一致: ", allok ? "PASS" : "FAIL")
end

main()
