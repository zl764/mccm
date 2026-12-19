# 转置 vs 折叠：信息影响对比
# ============================================================================
# 用户追问：前面说"每翻一倍 f，信息约减半"。如果是转置呢？来个对比。
#
# 核心对照：
#   - 转置 (i,j)↔(j,i) 是【同构】：等距变换，信息完全无损
#   - 折叠 f×f→1 是【有损】：argmin 聚合，信息按 1/f² 衰减
#   - 两者可交换：先折后转 == 先转后折（已验证）
#
# 验证维度：
#   1) 区分度(唯一owner数)：转置 vs 折叠 f=2 vs 转置+折叠
#   2) 转置重复多次：信息是否守恒（同构的幂等性）
#   3) 交叉验证：fold(transpose(g)) == transpose(fold(g))
#   4) 转置能否"恢复"折叠丢失的信息（不能）
#   5) 3D 情形：转置在 3D 下同样无损？
#
# 用法: julia --startup-file=no -t 8 transpose_vs_fold.jl
using Base.Threads

const Tag = Tuple{Int, Int}

struct Grid3
    N::Int
    op::Vector{Int32}
    oi::Vector{Int32}
    cnt::Vector{Int32}
end

struct GridOwn
    N::Int
    op::Vector{Int32}
    oi::Vector{Int32}
    cnt::Vector{Int32}
end
GridOwn(N::Int) = GridOwn(N, fill(typemax(Int32), N^2), fill(Int32(0), N^2), zeros(Int32,N^2))

@inline function claim_own!(g::GridOwn,i::Int,j::Int,tag::Tag)
    @inbounds begin
        k=(j-1)*g.N+i; g.cnt[k]+=1
        p=Int32(tag[1]); id=Int32(tag[2])
        if p<g.op[k] || (p==g.op[k] && id<g.oi[k]); g.op[k]=p; g.oi[k]=id; end
    end
end
@inline owner_own(g::GridOwn,k::Int) = g.op[k]==typemax(Int32) ? nothing : (g.op[k],g.oi[k])

function make_claims(N::Int,K::Int;reps::Int=3)
    [(i,j,(i+j+r,(i+j+r)%K)) for i in 1:N for j in 1:N for r in 0:reps-1]
end
function run_seq(ops,N::Int)
    g=GridOwn(N); for (i,j,t) in ops; claim_own!(g,i,j,t); end; return g
end

"转置网格"
function transpose_grid(g::GridOwn)
    N=g.N; out=GridOwn(N)
    for j in 1:N, i in 1:N
        k=(j-1)*N+i; k2=(i-1)*N+j
        out.op[k2]=g.op[k]; out.oi[k2]=g.oi[k]; out.cnt[k2]=g.cnt[k]
    end
    return out
end

function fold_own(g::GridOwn,f::Int)
    Nf=g.N÷f; out=GridOwn(Nf); N=g.N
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

"区分度：不同 owner 数"
function distinct(g::GridOwn)
    s=Set{Tuple{Int32,Int32}}()
    for k in 1:g.N^2; o=owner_own(g,k); o!==nothing && push!(s,o); end
    return length(s)
end

"纵指纹：按 owner 分组的计数（转置后应相同，只是坐标变了）"
function owner_hist(g::GridOwn)
    d=Dict{Tuple{Int32,Int32},Int}()
    for k in 1:g.N^2; o=owner_own(g,k); o!==nothing && (d[o]=get(d,o,0)+1); end
    return d
end

fp(g::GridOwn) = [owner_own(g,(j-1)*g.N+i) for j in 1:g.N for i in 1:g.N]

function main()
    println("=== 转置 vs 折叠：信息影响对比 ===")
    println("threads=",nthreads())
    println()

    N=64; ops=make_claims(N,8;reps=3); g=run_seq(ops,N)
    base=distinct(g); basehist=owner_hist(g)
    println("基准: N=$N, $(N*N) 格, 区分度=$base")
    println()

    # ---- 1) 区分度对比 ----
    println("--- 1) 区分度对比（唯一 owner 数）---")
    println("操作\t\t\t格数\t区分度\t相对基准\t信息损失")
    cases = Tuple{String,GridOwn}[
        ("原图", g),
        ("转置 ×1", transpose_grid(g)),
        ("转置 ×2", transpose_grid(transpose_grid(g))),
        ("转置 ×7", foldl((x,_)->transpose_grid(x), 1:7; init=g)),
        ("折叠 f=2", fold_own(g,2)),
        ("折叠 f=4", fold_own(g,4)),
        ("转置后折叠 f=2", fold_own(transpose_grid(g),2)),
        ("折叠 f=2 后转置", transpose_grid(fold_own(g,2))),
    ]
    for (name,gg) in cases
        d=distinct(gg); cells=gg.N*gg.N
        println("$name\t$cells\t$d\t$(round(d/base*100;digits=1))%\t$(round((1-d/base)*100;digits=1))%")
    end
    println()

    # ---- 2) 转置信息守恒 ----
    println("--- 2) 转置的信息守恒性 ---")
    println("  转置 ×1 区分度 == 原图: ", distinct(transpose_grid(g))==base ? "PASS" : "FAIL")
    println("  转置 ×7 区分度 == 原图: ", distinct(foldl((x,_)->transpose_grid(x),1:7;init=g))==base ? "PASS" : "FAIL")
    println("  转置 ×2 完全等于原图(转置是对合): ", fp(transpose_grid(transpose_grid(g)))==fp(g) ? "PASS" : "FAIL")
    println("  转置不改变 owner 直方图: ", owner_hist(transpose_grid(g))==basehist ? "PASS" : "FAIL")
    println()

    # ---- 3) 可交换性 ----
    println("--- 3) 转置与折叠可交换 ---")
    a=fold_own(transpose_grid(g),2)
    b=transpose_grid(fold_own(g,2))
    println("  先转后折 == 先折后转: ", fp(a)==fp(b) ? "PASS" : "FAIL")
    println("  两者区分度相同: ", distinct(a)==distinct(b) ? "PASS" : "FAIL")
    println()

    # ---- 4) 转置不能恢复折叠信息 ----
    println("--- 4) 转置能否恢复折叠丢失的信息 ---")
    gf=fold_own(g,2)
    println("  折叠后区分度=",distinct(gf)," (原图 $base)")
    println("  折叠后转置区分度=",distinct(transpose_grid(gf))," (仍为 ",distinct(gf),"，未恢复)")
    println("  折叠后转置再折叠 f=2, 区分度=",distinct(fold_own(transpose_grid(gf),2)))
    println("  → 转置不改变信息量，折叠的损失不可逆")
    println()

    # ---- 5) 3D 转置同样无损 ----
    println("--- 5) 3D 情形：转置同样无损 ---")
    # 3D 转置：交换 x 和 y（z 不变），也是等距变换
    N3=24
    g3=Grid3(N3,fill(typemax(Int32),N3^3),fill(Int32(0),N3^3),zeros(Int32,N3^3))
    for k in 1:N3, j in 1:N3, i in 1:N3, r in 0:2
        idx=(k-1)*N3*N3+(j-1)*N3+i
        p=i+j+k+r; id=p%8
        g3.cnt[idx]+=1
        if p<g3.op[idx] || (p==g3.op[idx] && id<g3.oi[idx]); g3.op[idx]=p; g3.oi[idx]=id; end
    end
    function distinct3(g::Grid3)
        s=Set{Tuple{Int32,Int32}}()
        for idx in 1:g.N^3; g.op[idx]==typemax(Int32) || push!(s,(g.op[idx],g.oi[idx])); end
        return length(s)
    end
    g3t=Grid3(N3,copy(g3.op),copy(g3.oi),copy(g3.cnt))
    for k in 1:N3, j in 1:N3, i in 1:N3
        a=(k-1)*N3*N3+(j-1)*N3+i
        b=(k-1)*N3*N3+(i-1)*N3+j
        g3t.op[b]=g3.op[a]; g3t.oi[b]=g3.oi[a]; g3t.cnt[b]=g3.cnt[a]
    end
    println("  3D 原图区分度=",distinct3(g3)," 转置后=",distinct3(g3t),
            " → ", distinct3(g3)==distinct3(g3t) ? "PASS(无损)" : "FAIL")
end
main()
