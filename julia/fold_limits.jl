# 折叠的上限在哪？—— 探索折叠的边界
# ============================================================================
# 追问：折叠没有上限吗？前面的实验只测了 f=2/3/4。
# 这里从多个角度探边界：
#
#   1) 数学上限：f 能超过 N 吗？f=N 会怎样？（N/f 取整 → 1 格）
#   2) 信息上限：反复折叠(fold(fold(...)))会怎样？信息单调丢失，何时归零？
#   3) 精度上限：owner 保留率随 f 增大如何衰减？有没有拐点？
#   4) 折叠 vs 折叠后继续工作：折到 1 格后还能"生长"吗？
#   5) 自适应折叠的上限：折到只剩热区时还能再折吗？
#
# 用法: julia --startup-file=no -t 8 fold_limits.jl
using Base.Threads
using Statistics

const Tag = Tuple{Int, Int}

struct GridOwn
    N::Int
    op::Vector{Int32}
    oi::Vector{Int32}
    cnt::Vector{Int32}
end
GridOwn(N::Int) = GridOwn(N, fill(typemax(Int32), N^2), fill(Int32(0), N^2), zeros(Int32, N^2))

@inline function claim_own!(g::GridOwn, i::Int, j::Int, tag::Tag)
    @inbounds begin
        k=(j-1)*g.N+i; g.cnt[k]+=1
        p=Int32(tag[1]); id=Int32(tag[2])
        if p<g.op[k] || (p==g.op[k] && id<g.oi[k]); g.op[k]=p; g.oi[k]=id; end
    end
end
@inline owner_own(g::GridOwn,k::Int) = g.op[k]==typemax(Int32) ? nothing : (g.op[k],g.oi[k])

function make_claims(N::Int,K::Int; reps::Int=3)
    ops=Vector{Tuple{Int,Int,Tag}}()
    for i in 1:N,j in 1:N,r in 0:reps-1
        push!(ops,(i,j,(i+j+r,(i+j+r)%K)))
    end
    return ops
end
function run_seq(ops,N::Int)
    g=GridOwn(N); for (i,j,t) in ops; claim_own!(g,i,j,t); end; return g
end

"折叠 f×f → 1（要求 N 能被 f 整除）"
function fold_own(g::GridOwn,f::Int)
    Nf=g.N÷f; Nf<1 && error("f > N: 折叠后 0 格")
    out=GridOwn(Nf); N=g.N
    for j in 1:N, i in 1:N
        o=owner_own(g,(j-1)*N+i); o===nothing && continue
        ui=(i-1)÷f+1; uj=(j-1)÷f+1; uk=(uj-1)*Nf+ui
        @inbounds begin
            out.cnt[uk]+=1
            if o[1]<out.op[uk] || (o[1]==out.op[uk] && o[2]<out.oi[uk])
                out.op[uk]=o[1]; out.oi[uk]=o[2]
            end
        end
    end
    return out
end

"逐格 owner 一致率（注意：均匀折叠下上限就是 1/f²，不代表语义错误）"
function retention(gfold::GridOwn, gref::GridOwn)
    N=gref.N; f=N÷gfold.N
    same=0; tot=0
    for j in 1:N, i in 1:N
        oref=owner_own(gref,(j-1)*N+i); oref===nothing && continue
        tot+=1
        ui=(i-1)÷f+1; uj=(j-1)÷f+1
        o=owner_own(gfold,(uj-1)*gfold.N+ui)
        (o!==nothing && o==oref) && (same+=1)
    end
    return same/tot
end

"语义正确性：每个折叠单元的 owner 是否等于成员 argmin（应恒 PASS，与 f 无关）"
function semantic_ok(gfold::GridOwn, gref::GridOwn)
    N=gref.N; f=N÷gfold.N; Nf=gfold.N
    for uj in 1:Nf, ui in 1:Nf
        bp=typemax(Int32); bid=typemax(Int32); found=false
        for jj in 1:f, ii in 1:f
            i=(ui-1)*f+ii; j=(uj-1)*f+jj
            o=owner_own(gref,(j-1)*N+i); o===nothing && continue
            found=true
            if o[1]<bp || (o[1]==bp && o[2]<bid); bp=o[1]; bid=o[2]; end
        end
        o=owner_own(gfold,(uj-1)*Nf+ui)
        if found != (o!==nothing) || (found && o != (bp,bid)); return false; end
    end
    return true
end

"信息量：不同 owner 的数量（折叠后唯一 owner 数，衡量剩余区分度）"
function distinct_owners(g::GridOwn)
    s=Set{Tuple{Int32,Int32}}()
    for idx in 1:g.N^2
        o=owner_own(g,idx); o!==nothing && push!(s,o)
    end
    return length(s)
end

function main()
    println("=== 折叠的上限在哪？===")
    println("threads=",nthreads())
    println()

    N=128; K=8
    ops=make_claims(N,K;reps=3)
    g=run_seq(ops,N)
    println("基准网格 N=$N ($(N*N) 格)，操作数=",length(ops))
    println()

    # ---- 1) 数学上限：f 从 2 扫到 N ----
    println("--- 1) f 增大：格数 / 语义正确性 / 剩余区分度 ---")
    println("  注：逐格一致率上限=1/f²，不代表语义错误；语义正确=折叠单元owner==成员argmin")
    println("f\t格数\t压缩\t语义正确\t唯一owner数\t逐格一致(上限1/f²)")
    for f in (2,4,8,16,32,64,128)
        gf=fold_own(g,f)
        r=retention(gf,g)
        println("$f\t$(gf.N*gf.N)\t$(round(N*N/(gf.N*gf.N);digits=1))×\t",
                semantic_ok(gf,g) ? "PASS" : "FAIL", "\t",
                distinct_owners(gf), "\t\t", round(r;digits=3), " (",round(1/f^2;digits=3),")")
    end
    println("  全精度唯一 owner 数 = ", distinct_owners(g))
    println()

    # ---- 2) 重复折叠：每次 f=2，直到 1 格 ----
    println("--- 2) 重复折叠：fold(fold(...,2),2)直到 1 格 ---")
    println("次数\t等效f\t格数\towner保留")
    cur=g; step=0
    while cur.N > 1
        cur=fold_own(cur,2); step+=1
        println("$step\t2^$step=$(2^step)\t$(cur.N*cur.N)\t",round(retention(cur,g);digits=3))
    end
    println("  → 落到 1×1 后无法再折（数学硬上限）")
    println()

    # ---- 3) 信息单调性：折叠后再折叠，信息只减不增 ----
    println("--- 3) 信息单调性：折叠是不可逆的(多对一) ---")
    g2=fold_own(g,2)
    g4=fold_own(g2,2)
    g4direct=fold_own(g,4)
    println("  fold(fold(g,2),2) == fold(g,4): ",
            [owner_own(g4,(j-1)*g4.N+i) for j in 1:g4.N for i in 1:g4.N] ==
            [owner_own(g4direct,(j-1)*g4direct.N+i) for j in 1:g4direct.N for i in 1:g4direct.N] ? "PASS" : "FAIL")
    println("  折叠是 argmin 聚合 → 丢弃的信息无法恢复（不可逆）")
    println()

    # ---- 4) 折到 1 格后还能工作吗 ----
    println("--- 4) 折到 1 格后的生长 ---")
    g1=fold_own(g,N)   # 1×1
    println("  1×1 owner = ", owner_own(g1,1))
    # 之后再认领：所有坐标映射到同一格
    g1b=GridOwn(1)
    for (i,j,t) in ops; claim_own!(g1b,1,1,t); end
    println("  全网格认领映射到 1 格后 owner = ", owner_own(g1b,1))
    println("  → 空间分辨率归零：所有格点无法区分（信息上限）")
    println()

    # ---- 5) 信息量-压缩的拐点 ----
    println("--- 5) 信息量-压缩权衡：真正的上限由信息量决定 ---")
    println("  语义正确性恒 PASS，但区分度(唯一 owner 数)随 f 衰减 → 信息上限")
    base=distinct_owners(g)
    for f in (2,4,8,16,32,64,128)
        gf=fold_own(g,f)
        d=distinct_owners(gf)
        println("  f=$f: 压缩 ",round(N*N/(gf.N*gf.N);digits=0), "×, 剩余区分度 ",
                d, "/",base," (",round(d/base*100;digits=1),"%)")
    end
    println("  → 语义永不出错，但可区分的结构信息随 f 单调丢失；f=N 时归零")
    println()

    # ---- 6) 自适应折叠的剩余上限 ----
    println("--- 6) 自适应折叠的极限：只保热区时，热区本身还能折吗 ---")
    N2=64; B=8; bs=N2÷B
    ops2=Vector{Tuple{Int,Int,Tag}}()
    for i in 1:N2,j in 1:N2
        d=max(abs(i-N2/2),abs(j-N2/2))
        reps=d<=N2/4 ? 3 : 1
        for r in 0:reps-1; push!(ops2,(i,j,(i+j+r,(i+j+r)%8))); end
    end
    ghot=run_seq(ops2,N2)
    println("  热区判定 cnt>=2，冷块可折 f=4/8/16")
    for df in (2,4,8)
        bs % df == 0 || continue
        # 统一折叠到 df 的简单版：整网格折 df，再看热区保留
        gf=fold_own(ghot,df)
        r=retention(gf,ghot)
        println("  均匀 f=$df: 保留=",round(r;digits=3))
    end
    println("  → 自适应折叠的极限 = 热区占比；热区越小，可折空间越大")
end
main()
