# 自适应折叠：按"亮处/暗处"选择性折叠
# ============================================================================
# 用户想法：折叠不必均匀，可以按需要选——比如折暗处(冷/空闲)、保留亮处(活跃)。
#
# 折叠依据（网格自身量，来自单调性，与并行节点数无关）：
#   cnt[k] = 该格被认领次数 → 亮(cnt 高)=活跃，暗(cnt 低)=冷
#
# 方案（统一 N×N 坐标，避免变长网格）：
#   把 N×N 切成 B×B 块；每块按平均 cnt 决定折叠率：
#     亮块 → f=1（逐格保留全精度）
#     暗块 → f=dark_f（dark_f×dark_f 合成 1 单元，owner=成员 argmin）
#   输出统一 N×N：亮块逐格写，暗块只在单元左上角写结果。
#   有效单元数 = 非空输出格数（衡量内存/计算量）。
#
# 精度度量（关键）：折叠有损，逐格"与全精度一致"对折叠本身不公平。
#   改用【分区 owner 保留率】：
#     亮区保留率 = 亮区非空格中 owner 与基准相同的比例
#     暗区保留率 = 暗区非空格中 owner 与基准相同的比例
#   于是"折暗保亮"应表现为：亮区≈1.0，暗区较低。
#
# 对比策略：
#   uniform f2/f4      : 全网格均匀折（基线）
#   adaptive_dark      : 折暗保亮（亮块 f=1，暗块 f=4）
#   adaptive_bright    : 折亮保暗（反着来，对照——验证"该折暗处"）
#
# 用法: julia --startup-file=no -t 8 adaptive_fold.jl
using Base.Threads
using Statistics

include("mccm_fast.jl")

"构造亮暗分明网格：中心亮(reps 次竞争)，边缘暗(1 次)"
function make_bright_dark(N::Int; reps::Int=3, bright_ratio::Float64=0.5)
    ops = Vector{Tuple{Int,Int,Tag}}()
    sizehint!(ops, N*N*reps)
    for i in 1:N, j in 1:N
        d = max(abs(i - N/2), abs(j - N/2))
        r = d <= N*bright_ratio/2 ? reps : 1
        for k in 0:r-1
            push!(ops, (i, j, (i + j + k, (i + j + k) % 8)))
        end
    end
    return ops
end

"块的平均 cnt"
function block_avg_cnt(g::GridOwn, bi::Int, bj::Int, B::Int, bs::Int)
    N = g.N; s = 0
    for j in bj*bs+1:(bj+1)*bs, i in bi*bs+1:(bi+1)*bs
        s += g.cnt[(j-1)*N+i]
    end
    return s / (bs*bs)
end

"""
自适应折叠。mode ∈ {:dark, :bright}：
- :dark  亮块(f=1)保留、暗块折 dark_f  → 保亮折暗
- :bright 亮块折 dark_f、暗块保留       → 折亮保暗（对照）
"""
function adaptive_fold(g::GridOwn, B::Int, thr::Float64, dark_f::Int; mode::Symbol=:dark)
    N = g.N; out = GridOwn(N)
    bs = N ÷ B
    (bs*B == N && bs % dark_f == 0) || error("N/B and bs/dark_f must be integers")
    filled = falses(N, N)
    for bj in 0:B-1, bi in 0:B-1
        avg = block_avg_cnt(g, bi, bj, B, bs)
        is_bright = avg >= thr
        do_fold = (mode == :dark) ? !is_bright : is_bright
        if !do_fold
            # 保留：逐格搬 owner
            for j in bj*bs+1:(bj+1)*bs, i in bi*bs+1:(bi+1)*bs
                k = (j-1)*N+i
                o = owner_own(g, k)
                o === nothing && continue
                out.op[k] = o[1]; out.oi[k] = o[2]
                filled[i,j] = true
            end
        else
            # 折叠：dark_f×dark_f → 1 单元
            nsub = bs ÷ dark_f
            for sj in 0:nsub-1, si in 0:nsub-1
                bp = typemax(Int32); bid = typemax(Int32); found = false
                for jj in 1:dark_f, ii in 1:dark_f
                    i = bi*bs + si*dark_f + ii
                    j = bj*bs + sj*dark_f + jj
                    o = owner_own(g, (j-1)*N+i)
                    o === nothing && continue
                    found = true
                    if o[1] < bp || (o[1] == bp && o[2] < bid)
                        bp = o[1]; bid = o[2]
                    end
                end
                if found
                    oi = bi*bs + si*dark_f + 1
                    oj = bj*bs + sj*dark_f + 1
                    k = (oj-1)*N+oi
                    out.op[k] = bp; out.oi[k] = bid
                    filled[oi,oj] = true
                end
            end
        end
    end
    return out, filled
end

"均匀折叠（基线），输出 N/f × N/f"
function uniform_fold(g::GridOwn, f::Int)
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

"分区 owner 保留率：(亮区, 暗区) 各自非空格中 owner==基准 的比例"
function zone_accuracy(gfold_uniform, filled::Union{Nothing,AbstractMatrix{Bool}}, gref::GridOwn,
                        N::Int, bright_ratio::Float64; f::Int=1)
    same_b = 0; tot_b = 0; same_d = 0; tot_d = 0
    for j in 1:N, i in 1:N
        oref = owner_own(gref, (j-1)*N+i)
        oref === nothing && continue
        is_bright = max(abs(i-N/2), abs(j-N/2)) <= N*bright_ratio/2
        # 取折叠后该位置的 owner
        o = if filled === nothing
            # 均匀折叠
            Nf = gfold_uniform.N; ff = N ÷ Nf
            owner_own(gfold_uniform, (((j-1)÷ff+1)-1)*Nf + ((i-1)÷ff+1))
        else
            filled[i,j] ? owner_own(gfold_uniform, (j-1)*N+i) : nothing
        end
        if is_bright
            tot_b += 1; (o !== nothing && o == oref) && (same_b += 1)
        else
            tot_d += 1; (o !== nothing && o == oref) && (same_d += 1)
        end
    end
    return (same_b/max(tot_b,1), same_d/max(tot_d,1))
end

# ---------------------------------------------------------------------------
function main()
    println("=== 自适应折叠：按亮处/暗处选择性折叠 ===")
    println("threads=", nthreads())
    println()

    N = 400; B = 10; bs = N÷B; br = 0.5
    ops = make_bright_dark(N; reps=3, bright_ratio=br)
    gref = run_sequential(ops, N)
    println("N=$N  块 B=$B (每块 $bs×$bs)  操作数=", length(ops))
    avgs = [block_avg_cnt(gref, bi, bj, B, bs) for bj in 0:B-1 for bi in 0:B-1]
    thr = (minimum(avgs) + maximum(avgs)) / 2   # 亮(cnt=3)暗(cnt=1)之间是 2.0
    n_bright = count(x -> x >= thr, avgs)
    println("块 avg cnt: ", round(minimum(avgs);digits=2), "..", round(maximum(avgs);digits=2),
            "  阈值=", round(thr;digits=2), "  亮块=", n_bright, "/", B*B)
    println()
    println("策略\t\t\t有效单元\t压缩\t亮区保留\t暗区保留\t耗时ms")

    # 全精度
    println("全精度\t\t\t", N*N, "\t1.0×\t1.000\t\t1.000\t\t-")

    # 均匀
    for f in (2, 4)
        t = @elapsed gf = uniform_fold(gref, f)
        ab, ad = zone_accuracy(gf, nothing, gref, N, br)
        cells = gf.N * gf.N
        println("uniform f=$f\t\t", cells, "\t", round(N*N/cells;digits=2), "×\t",
                round(ab;digits=3), "\t\t", round(ad;digits=3), "\t\t", round(t*1000;digits=2))
    end

    # 自适应：折暗保亮 / 折亮保暗
    for (name, mode) in (("自适应(折暗保亮)", :dark), ("自适应(折亮保暗)", :bright))
        t = @elapsed (gf, filled) = adaptive_fold(gref, B, thr, 4; mode=mode)
        ab, ad = zone_accuracy(gf, filled, gref, N, br)
        cells = count(filled)
        println("$name\t", cells, "\t", round(N*N/cells;digits=2), "×\t",
                round(ab;digits=3), "\t\t", round(ad;digits=3), "\t\t", round(t*1000;digits=2))
    end
    println()
    println("解读：")
    println("  uniform f=4 把亮暗一起折 → 亮区精度也丢(保留率低)。")
    println("  自适应(折暗保亮) 亮区≈1.0、暗区下降 → 用暗区精度换内存，保住活跃区。")
    println("  自适应(折亮保暗) 反着来 → 亮区精度崩，证明该折的是暗处而非亮处。")
end

main()
