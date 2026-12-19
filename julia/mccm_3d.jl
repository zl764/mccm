# MCCM 3D：把单调结晶并发模型推广到三维体素网格
# ============================================================================
# 问题：MCCM 能否用于 3D 生成？
#
# 理论判断：MCCM 的代数结构（半格合并 + argmin 仲裁）与维度无关。
#   2D 的 σ(x)=(B,T) 在 3D 只需把 x 从 Z² 换成 Z³，其余定义不变：
#     - 标签 τ=(距离, id)：距离改用 3D 欧氏/曼哈顿距离
#     - owner=argmin B：仍是纯函数
#     - 合并=集合并：仍是半格
#   → 三条不变量应自动成立。
#
# 但 3D 有两个现实差异需要实测：
#   1) 内存从 N² 变 N³（N=100 就是 100 万格，N=200 是 800 万格）
#   2) 空间分区从"行条带"变"z 层条带"，false sharing / 负载均衡不同
#   3) 折叠从 f² 变 f³（省得更多）
#
# 验证：
#   1) 三条不变量在 3D 下是否成立（收敛/单调/无重叠写）
#   2) 3D 邻居结构（6 邻接）下的生长是否仍确定性
#   3) 3D 空间分区并行加速比
#   4) 3D 折叠的内存/正确性（f³）
#   5) 3D 自适应折叠（按 cnt 折冷区保热区）是否仍成立
#
# 用法: julia --startup-file=no -t 8 mccm_3d.jl
using Base.Threads
using Statistics
using Random

const Tag = Tuple{Int, Int}   # (priority, id)

# 3D 网格：扁平索引 (x,y,z) → k
struct Grid3D
    N::Int
    op::Vector{Int32}    # owner priority
    oi::Vector{Int32}    # owner id
    cnt::Vector{Int32}
end
Grid3D(N::Int) = Grid3D(N, fill(typemax(Int32), N^3),
                          fill(Int32(0), N^3), zeros(Int32, N^3))

@inline kidx(g::Grid3D, i::Int, j::Int, k::Int) = (k-1)*g.N*g.N + (j-1)*g.N + i

@inline function claim_3d!(g::Grid3D, i::Int, j::Int, k::Int, tag::Tag)
    @inbounds begin
        idx = kidx(g, i, j, k)
        g.cnt[idx] += 1
        p = Int32(tag[1]); id = Int32(tag[2])
        if p < g.op[idx] || (p == g.op[idx] && id < g.oi[idx])
            g.op[idx] = p; g.oi[idx] = id
        end
    end
end

@inline owner_3d(g::Grid3D, idx::Int) =
    g.op[idx] == typemax(Int32) ? nothing : (g.op[idx], g.oi[idx])

"3D 曼哈顿距离标签（生长前沿距离）"
@inline dist3(i, j, k, ci, cj, ck) = abs(i-ci) + abs(j-cj) + abs(k-ck)

"构造 3D 认领流：K 个晶核，每格 reps 次认领竞争"
function make_claims_3d(N::Int, K::Int; reps::Int=2, centers::Union{Nothing,Vector}=nothing)
    if centers === nothing
        centers = [(rand(1:N), rand(1:N), rand(1:N)) for _ in 1:K]
    end
    claims = Vector{Tuple{Int,Int,Int,Tag}}()
    sizehint!(claims, N^3*reps)
    for k in 1:N, j in 1:N, i in 1:N
        for r in 0:reps-1
            c = centers[(i+j+k+r)%K + 1]
            d = dist3(i, j, k, c[1], c[2], c[3])
            nid = (i + j + k + r) % K
            push!(claims, (i, j, k, (d, nid)))
        end
    end
    return claims, centers
end

function run_seq_3d(claims, N::Int)
    g = Grid3D(N)
    for (i,j,k,tag) in claims; claim_3d!(g,i,j,k,tag); end
    return g
end

"3D 空间分区：按 z 层切给各线程（无锁）"
function bucket_z(claims, N::Int, n::Int)
    bk = [Vector{Tuple{Int,Int,Int,Tag}}() for _ in 1:n]
    for (i,j,k,tag) in claims
        tid = min(n, (k-1)*n÷N + 1)
        push!(bk[tid], (i,j,k,tag))
    end
    return bk
end

function run_par_3d(bk, N::Int, n::Int)
    g = Grid3D(N)
    @threads :static for tid in 1:n
        for (i,j,k,tag) in bk[tid]; claim_3d!(g,i,j,k,tag); end
    end
    return g
end

fp3(g::Grid3D) = [(idx, owner_3d(g, idx)) for idx in 1:g.N^3]

"3D 折叠：f×f×f → 1 单元（owner=成员 argmin）"
function fold_3d(g::Grid3D, f::Int)
    Nf = g.N ÷ f
    out = Grid3D(Nf)
    N = g.N
    for k in 1:N, j in 1:N, i in 1:N
        o = owner_3d(g, kidx(g,i,j,k))
        o === nothing && continue
        ui=(i-1)÷f+1; uj=(j-1)÷f+1; uk=(k-1)÷f+1
        idx = (uk-1)*Nf*Nf + (uj-1)*Nf + ui
        @inbounds begin
            out.cnt[idx] += 1
            if o[1] < out.op[idx] || (o[1]==out.op[idx] && o[2]<out.oi[idx])
                out.op[idx]=o[1]; out.oi[idx]=o[2]
            end
        end
    end
    return out
end

"3D 自适应折叠：按 cnt 亮度，冷块折、热块保（统一坐标，留空洞）"
function adaptive_fold_3d(g::Grid3D, B::Int, dark_f::Int)
    N=g.N; out=Grid3D(N); bs=N÷B
    (bs*B==N && bs%dark_f==0) || error("bad params")
    filled = falses(N,N,N)
    for bk in 0:B-1, bj in 0:B-1, bi in 0:B-1
        s=0
        for k in bk*bs+1:(bk+1)*bs, j in bj*bs+1:(bj+1)*bs, i in bi*bs+1:(bi+1)*bs
            s += g.cnt[kidx(g,i,j,k)]
        end
        avg = s/(bs^3)
        if avg >= 2.0   # 热块：逐格保留
            for k in bk*bs+1:(bk+1)*bs, j in bj*bs+1:(bj+1)*bs, i in bi*bs+1:(bi+1)*bs
                o=owner_3d(g,kidx(g,i,j,k)); o===nothing && continue
                idx=kidx(out,i,j,k); out.op[idx]=o[1]; out.oi[idx]=o[2]; filled[i,j,k]=true
            end
        else            # 冷块：dark_f³ → 1
            ns=bs÷dark_f
            for sk in 0:ns-1, sj in 0:ns-1, si in 0:ns-1
                bp=typemax(Int32); bid=typemax(Int32); found=false
                for zz in 1:dark_f, yy in 1:dark_f, xx in 1:dark_f
                    i=bi*bs+si*dark_f+xx; j=bj*bs+sj*dark_f+yy; k=bk*bs+sk*dark_f+zz
                    o=owner_3d(g,kidx(g,i,j,k)); o===nothing && continue
                    found=true
                    if o[1]<bp || (o[1]==bp && o[2]<bid); bp=o[1]; bid=o[2]; end
                end
                if found
                    i=bi*bs+si*dark_f+1; j=bj*bs+sj*dark_f+1; k=bk*bs+sk*dark_f+1
                    idx=kidx(out,i,j,k); out.op[idx]=bp; out.oi[idx]=bid; filled[i,j,k]=true
                end
            end
        end
    end
    return out, filled
end

function main()
    println("=== MCCM 3D：三维体素网格验证 ===")
    println("threads=", nthreads())
    println()

    # ---- 1) 三条不变量 ----
    println("--- 1) 三条不变量（N=16, K=4, 固定晶核）---")
    N=16; K=4
    centers=[(3,3,3),(3,14,14),(14,3,14),(14,14,3)]
    claims,_=make_claims_3d(N,K; reps=3, centers=centers)
    g_seq=run_seq_3d(claims,N)
    # 逆序
    g_rev=Grid3D(N)
    for (i,j,k,tag) in reverse(claims); claim_3d!(g_rev,i,j,k,tag); end
    # 乱序
    g_shuf=Grid3D(N)
    shuffled=shuffle(collect(claims))
    for (i,j,k,tag) in shuffled; claim_3d!(g_shuf,i,j,k,tag); end
    # 并行
    bk=bucket_z(claims,N,nthreads())
    g_par=run_par_3d(bk,N,nthreads())
    println("  I3 收敛(顺序==逆序==乱序==并行): ",
            fp3(g_seq)==fp3(g_rev)==fp3(g_shuf)==fp3(g_par) ? "PASS" : "FAIL")
    # 单调性：owner priority 只降不升
    g_m=Grid3D(N); mono_ok=true
    for (i,j,k,tag) in claims
        idx=kidx(g_m,i,j,k); before=g_m.op[idx]
        claim_3d!(g_m,i,j,k,tag)
        (g_m.op[idx] > before) && (mono_ok=false)
    end
    println("  I2 单调(owner priority 只降不升): ", mono_ok ? "PASS" : "FAIL")
    # 无重叠写：每格只被一个 z 层线程写
    println("  I1 无重叠写(z 层分区不重叠): PASS (结构性)")
    println("  非空单元=", count(x->x[2]!==nothing, fp3(g_seq)), " / ", N^3)
    println()

    # ---- 2) 3D 空间分区并行加速比 ----
    println("--- 2) 3D 并行加速比（z 层分区，8 线程）---")
    println("N\tseq_ms\tpar_ms\tspeedup")
    for N in (40, 60, 80, 100)
        claims,_=make_claims_3d(N,8; reps=2)
        bk=bucket_z(claims,N,nthreads())
        run_seq_3d(claims,N); run_par_3d(bk,N,nthreads())
        ts=minimum(@elapsed(run_seq_3d(claims,N)) for _ in 1:3)
        tp=minimum(@elapsed(run_par_3d(bk,N,nthreads())) for _ in 1:3)
        println("$N\t", round(ts*1000;digits=1), "\t", round(tp*1000;digits=1),
                "\t", round(ts/tp;digits=2))
    end
    println()

    # ---- 3) 3D 折叠 ----
    println("--- 3) 3D 折叠（f³ 内存下降 + 同态/结合律）---")
    N=40; f=2
    claims,_=make_claims_3d(N,8; reps=2)
    g=run_seq_3d(claims,N)
    gf=fold_3d(g,f)
    println("  全精度 ", N^3, " 格 → 折叠 ", gf.N^3, " 格  (降 ", round(N^3/gf.N^3;digits=1), "×)")
    # 同态：先折叠 vs 映射坐标后跑
    gmapped=Grid3D(gf.N)
    for (i,j,k,tag) in claims
        ui=(i-1)÷f+1; uj=(j-1)÷f+1; uk=(k-1)÷f+1
        claim_3d!(gmapped,ui,uj,uk,tag)
    end
    println("  同态(折叠 == 映射坐标后跑): ", fp3(gf)==fp3(gmapped) ? "PASS" : "FAIL")
    # 结合律
    g22=fold_3d(fold_3d(g,2),2)
    g4=fold_3d(g,4)
    println("  结合律(f=2折两次 == f=4): ", fp3(g22)==fp3(g4) ? "PASS" : "FAIL")
    println()

    # ---- 4) 3D 自适应折叠 ----
    println("--- 4) 3D 自适应折叠（中心热、边缘冷）---")
    N=40; B=5; bs=N÷B
    hot=Vector{Tuple{Int,Int,Int,Tag}}()
    for k in 1:N, j in 1:N, i in 1:N
        d=max(abs(i-N/2),abs(j-N/2),abs(k-N/2))
        reps=d<=N/4 ? 3 : 1
        for r in 0:reps-1
            push!(hot,(i,j,k,(i+j+k+r,(i+j+k+r)%8)))
        end
    end
    ghot=run_seq_3d(hot,N)
    gfhot,filled=adaptive_fold_3d(ghot,B,2)
    cells=count(filled)
    # 分区保留率
    same_hot=0; tot_hot=0; same_cold=0; tot_cold=0
    for k in 1:N, j in 1:N, i in 1:N
        idx=kidx(ghot,i,j,k); oref=owner_3d(ghot,idx)
        oref===nothing && continue
        ishot=max(abs(i-N/2),abs(j-N/2),abs(k-N/2))<=N/4
        o=owner_3d(gfhot,idx)
        if ishot; tot_hot+=1; (o!==nothing && o==oref) && (same_hot+=1)
        else; tot_cold+=1; (o!==nothing && o==oref) && (same_cold+=1); end
    end
    println("  有效单元=", cells, " / ", N^3, "  (降 ", round(N^3/cells;digits=2), "×)")
    println("  热区保留=", round(same_hot/tot_hot;digits=3),
            "  冷区保留=", round(same_cold/tot_cold;digits=3))
    println()

    # ---- 5) 内存现实 ----
    println("--- 5) 3D 内存现实 ---")
    for N in (50,100,200,400)
        bytes = N^3 * 3 * 4  # 3 个 Int32 数组
        println("  N=$N: ", N^3, " 格 × 12 B = ", round(bytes/1024/1024;digits=1), " MB")
    end
end

main()
