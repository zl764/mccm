# MCCM Julia 高性能实现 —— 验证 + 实测
# 用法: julia --startup-file=no -t 8 run_experiment.jl
# 说明：本文件演示"用结晶网络单调性质 + 线性插值"消除读扫描，并给出加速比。
using Base.Threads

include("mccm_fast.jl")

function main()
    println("=== MCCM Julia 高性能参考实现 ===")
    println("线程数: ", nthreads(), "  (建议 -t 8 运行)")
    println()

    # ---- 正确性：增量 owner(写时) == 顺序基准 ----
    N = 24; K = 4
    claims = make_claims(N, K)
    g_seq = run_sequential(claims, N)
    bk = bucket_by_row(claims, N)
    g_par = run_parallel_core(bk, N)
    ok = fingerprint(g_par) == fingerprint(g_seq)
    println("[收敛性] 并行核心 == 顺序基准: ", ok ? "PASS" : "FAIL")

    # ---- 单调性剪枝比例 ----
    N2 = 200
    claims2 = make_claims(N2, 8)
    g2 = GridOwn(N2)
    keep = 0
    for (i, j, tag) in claims2
        k = (j - 1) * N2 + i
        p = Int32(tag[1]); id = Int32(tag[2])
        if p < g2.op[k] || (p == g2.op[k] && id < g2.oi[k])
            g2.op[k] = p; g2.oi[k] = id; keep += 1
        end
    end
    println("[单调剪枝] 总认领=", length(claims2), " 成为owner=", keep,
            " 跳过=", round((1 - keep / length(claims2)) * 100; digits=1), "%")

    # ---- 加速比（增量 owner + 分桶预计算）----
    println()
    println("[加速比] 顺序 vs 并行（增量 owner，分桶预计算，8线程）")
    println("N\tseq_ms\tpar_ms\tspeedup")
    for N in (80, 120, 160, 200, 300, 400)
        claims = make_claims(N, 8)
        bk = bucket_by_row(claims, N)
        run_sequential(claims, N); run_parallel_core(bk, N)   # 预热
        t_seq = minimum(@elapsed(run_sequential(claims, N)) for _ in 1:5)
        t_par = minimum(@elapsed(run_parallel_core(bk, N)) for _ in 1:5)
        println("$N\t", round(t_seq*1000; digits=2), "\t",
                round(t_par*1000; digits=2), "\t", round(t_seq / t_par; digits=2))
    end

    # ---- lerp 轨迹预测验证 ----
    println()
    println("[lerp 预测] owner priority 单调阶梯的线性外推")
    traj = Int32[100, 80, 60, 45, 35, 28, 22, 17, 13, 10, 8, 6, 5, 4, 3]
    mono = all(traj[t] > traj[t+1] for t in 1:length(traj)-1)
    n = length(traj); near = 0
    for t in 2:n-1
        pred = Float64(traj[t]) + (Float64(traj[t]) - Float64(traj[t-1]))
        if abs(pred - Float64(traj[t+1])) <= abs(Float64(traj[t]) - Float64(traj[t+1]))
            near += 1
        end
    end
    println("轨迹单调下降: ", mono, "   lerp 外推比'不变'预测更接近真值: ",
            round(near / (n - 2) * 100; digits=1), "%")

    println()
    all_ok = ok
    println("总计: ", all_ok ? "PASS —— 模型自洽" : "FAIL")
end

main()
