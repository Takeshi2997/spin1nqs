#!/usr/bin/env julia
#=
ed_scan.jl : ダイマー気体／ダイマーソリトンの境界探し用 ED（1 パラメータ点を計算して CSV に 1 行出力）

使い方（引数はすべて key=value）:
  julia ed_scan.jl N=8 kmax=6 ratio=0.2 u0=3.0 L=12.566370614359172 outfile=results/xxx.csv

主な引数（省略時の値）:
  N=8            粒子数
  kmax=6         角運動量の切断 ℓc
  ratio=0.0      物理的な c0/c2（2 未満。一重項が引力）
  u0=3.0         |u0| = |c0 - 2c2| を固定して c2 = u0/(2 - ratio), c0 = ratio*c2 とする
  c2=            指定すると |u0| 固定の代わりに c2 を固定（c0 = ratio*c2）
  L=2π           周長。LperN を指定すると L = LperN*N（密度一定）
  h=1.0          ħ²/2m
  Mz=0           M_z セクター
  k1=true        全運動量 K=1 セクターの最低エネルギーも計算（回転子判定）
  channel=false  スピン交換込みの相関を計算し、補正後の g0(0)/g2(0) を出す（重い）
  wsym=false     w_sym を計算（重い）
  renorm=true    false にすると裸の結合（c0, c2 をそのまま）で計算（くりこみの検証用）
  savegs=false   基底状態ベクトルを <outfile 拡張子なし>_gs.jls に保存（忠実度感受率用）
  outfile=results/N{N}_k{kmax}_r{ratio}.csv

結合定数は cutoff_renormalization.md の方法で自動的にくりこむ
（各チャネルで、環上の 2 粒子の厳密な最低エネルギーを再現するように裸の結合を決める）。
=#

using SparseArrays
using LinearAlgebra
using KrylovKit
using Printf
using Serialization
using Dates

include("exact_hamiltonian.jl")
using .Exact
include("ed_lib.jl")

# ============================================================
# 引数
# ============================================================
function parse_args(args)
    d = Dict{String, String}()
    for a in args
        occursin("=", a) || error("引数は key=value の形で指定してください: $a")
        k, v = split(a, "=", limit = 2)
        d[String(k)] = String(v)
    end
    return d
end
getf(d, k, def::Float64) = haskey(d, k) ? parse(Float64, d[k]) : def
geti(d, k, def::Int)     = haskey(d, k) ? parse(Int, d[k]) : def
getb(d, k, def::Bool)    = haskey(d, k) ? parse(Bool, d[k]) : def

# ============================================================
# 結合定数のくりこみ
# ============================================================
"""対 (ℓ, -ℓ) の相対運動エネルギー ε_ℓ = 2h (2πℓ/L)²"""
pair_kinetic(l, L, h) = 2h * (2π * l / L)^2

"""1 変数の二分法（f(a) と f(b) の符号が異なること）"""
function bisect(f, a, b; tol = 1e-15, maxit = 300)
    fa = f(a)
    for _ in 1:maxit
        m = (a + b) / 2
        fm = f(m)
        (sign(fm) == sign(fa)) ? (a = m; fa = fm) : (b = m)
        abs(b - a) < tol * max(1.0, abs(m)) && break
    end
    return (a + b) / 2
end

"""
周長 L の環上の 2 粒子（全運動量 0）の最低エネルギー（連続系の厳密解）。
  u < 0: 束縛状態  κ tanh(κL/2) = |u|/(4h),  E = -2hκ²
  u > 0: 散乱状態  k tan (kL/2) =  u /(4h),  E = +2hk²   (0 < k < π/L)
"""
function ring_two_body_energy(u::Float64, L::Float64, h::Float64)
    u == 0.0 && return 0.0
    if u < 0
        κ = bisect(k -> k * tanh(k * L / 2) - abs(u) / (4h), 1e-14, abs(u) / (4h) + 10 / L)
        return -2h * κ^2
    else
        k = bisect(k -> k * tan(k * L / 2) - u / (4h), 1e-14, (π / L) * (1 - 1e-14))
        return 2h * k^2
    end
end

"""
物理的なチャネル結合 u から裸の結合 u_bare を求める。
切断した空間の 2 粒子の固有値条件 1 = -(u_b/L) Σ_{|ℓ|≤ℓc} 1/(ε_ℓ - E) に、
環上の厳密な 2 粒子エネルギー E を代入して u_b を決める：
    u_b = -L / Σ_{|ℓ|≤ℓc} 1/(ε_ℓ - E)
⇔ 1/u_b = 1/u + (1/L) Σ_{|ℓ|>ℓc} 1/(ε_ℓ - E)
これで N=2 の ED は各チャネルで厳密解（をローパスしたもの）を再現する。
u < 0（束縛）、u > 0（斥力）のどちらにも、また五重項が引力の場合にも使える。
"""
function bare_coupling(u::Float64, L::Float64, h::Float64, kc::Int)
    u == 0.0 && return 0.0
    E = ring_two_body_energy(u, L, h)
    return -L / sum(1 / (pair_kinetic(l, L, h) - E) for l in -kc:kc)
end

"""接触の補正因子 du_bare/du（数値微分。u ≈ 0 では 1）"""
function dbare_du(u::Float64, L::Float64, h::Float64, kc::Int)
    δ = 1e-6 * max(abs(u), 1.0)
    abs(u) <= 2δ && return 1.0
    return (bare_coupling(u + δ, L, h, kc) - bare_coupling(u - δ, L, h, kc)) / (2δ)
end

function renormalize(c0, c2, L, h, kc)
    u0, u2 = c0 - 2c2, c0 + c2
    u0b, u2b = bare_coupling(u0, L, h, kc), bare_coupling(u2, L, h, kc)
    c2b = (u2b - u0b) / 3
    c0b = u2b - c2b
    return (u0 = u0, u2 = u2, u0b = u0b, u2b = u2b, c0b = c0b, c2b = c2b,
            d0 = dbare_du(u0, L, h, kc), d2 = dbare_du(u2, L, h, kc))
end

# ============================================================
# 対角化
# ============================================================
function solve_sector(N, kc, L, h, c0b, c2b, Mz, P; nev = 2)
    n_modes = 2kc + 1
    params = SystemParams(kc, n_modes, L, h, c0b, c2b)
    basis = enumerate_basis(N, n_modes, kc, Mz, P, true)
    dim = length(basis)
    dim == 0 && error("セクターが空です (N=$N, kmax=$kc, Mz=$Mz, P=$P)")
    index = Dict{eltype(basis), Int}()
    sizehint!(index, dim)
    for (i, occ) in enumerate(basis)
        index[occ] = i
    end
    H = build_hamiltonian(basis, index, params)
    nev = min(nev, dim)
    if dim <= 400
        Fe = eigen(Hermitian(Matrix(H)))
        vals = Fe.values[1:nev]
        vecs = [Fe.vectors[:, i] for i in 1:nev]
    else
        vals, vecs, info = eigsolve(H, dim, nev, :SR; issymmetric = true,
                                    krylovdim = 60, maxiter = 500, tol = 1e-12)
        info.converged < nev && @warn "Lanczos が収束していません" N kc P info.converged
        vals = vals[1:nev]
    end
    gs = real.(vecs[1])
    gs ./= norm(gs)
    return (vals = real.(vals), gs = gs, basis = basis, index = index, dim = dim)
end

# ============================================================
# 診断量
# ============================================================
"""密度相関の要約: gρ(0), gρ(L/2), gρ が gρ(0)/2 になる距離, gρ が 1 を切る距離"""
function density_summary(rho2_q, kc, L, N; nx = 2001)
    q_range = -2kc:2kc
    x = collect(range(0.0, L / 2, length = nx))
    k = (2π / L) .* collect(q_range)
    W = cis.(-(x * k'))
    Sq = vec(sum(rho2_q, dims = (2, 3)))          # Σ_ab ρ2(q)（正規順序）
    G = real.(W * Sq) ./ L^2
    g = G ./ (N * (N - 1) / L^2)
    ih = findfirst(<=(g[1] / 2), g)
    i1 = findfirst(<=(1.0), g)
    # 秩序変数：最低波数の密度フーリエ成分  m_n = sqrt(⟨ρ_q ρ_{-q}⟩)/N,  q = 2πn/L
    #   ⟨ρ_q ρ_{-q}⟩ = N + Σ_ab ρ2(q)   （一様なら m ~ N^{-1/2}、局在したソリトンなら m → |形状因子| = O(1)）
    m1 = sqrt(max(N + real(Sq[2kc + 2]), 0.0)) / N
    m2 = sqrt(max(N + real(Sq[2kc + 3]), 0.0)) / N
    return (g0 = g[1], gL2 = g[end], m1 = m1, m2 = m2,
            xhalf = ih === nothing ? NaN : x[ih],
            xone  = i1 === nothing ? NaN : x[i1])
end

"""q = 0 成分だけのスピン交換込み二体相関から W_S と ⟨F²⟩ を求める（軽い）"""
function pair_weights_q0(gs, basis, index, kc, N)
    n_modes = 2kc + 1
    R0 = zeros(3, 3, 3, 3)
    cell(m, s) = (s - 1) * n_modes + m
    occ = similar(basis[1])
    occupied = Int[]
    for (j, occ_j) in enumerate(basis)
        cj = gs[j]
        abs(cj) < 1e-14 && continue
        empty!(occupied)
        for cc in eachindex(occ_j)
            occ_j[cc] > 0 && push!(occupied, cc)
        end
        copyto!(occ, occ_j)
        for i1 in occupied, i2 in occupied
            n1 = Int(occ_j[i1])
            n2 = Int(occ_j[i2]) - (i1 == i2 ? 1 : 0)
            n2 <= 0 && continue
            amp0 = sqrt(Float64(n1 * n2))
            c, m1 = divrem(i1 - 1, n_modes) .+ 1
            d, m2 = divrem(i2 - 1, n_modes) .+ 1
            occ[i1] -= 1; occ[i2] -= 1
            for a in 1:3
                b = c + d - a
                (1 <= b <= 3) || continue
                j2 = cell(m2, b); occ[j2] += 1; amp = amp0 * sqrt(Float64(occ[j2]))
                j1 = cell(m1, a); occ[j1] += 1; amp *= sqrt(Float64(occ[j1]))
                i = get(index, occ, 0)
                i != 0 && (R0[a, b, c, d] += gs[i] * cj * amp)
                occ[j1] -= 1; occ[j2] -= 1
            end
            occ[i1] += 1; occ[i2] += 1
        end
    end
    M = spin_matrices_s()
    Wof(Mat) = sum(Mat .* R0)
    Wρ, W0, W2, WFF = Wof(M.I), Wof(M.P0), Wof(M.P2), Wof(M.FF)
    F2 = WFF + 2N
    F = (-1 + sqrt(max(1 + 4F2, 0.0))) / 2
    return (Wρ = Wρ, W0 = W0, W2 = W2, F = F)
end

# ============================================================
# メイン
# ============================================================
function main(args)
    d = parse_args(args)
    N     = geti(d, "N", 8)
    kc    = geti(d, "kmax", 6)
    r     = getf(d, "ratio", 0.0)
    h     = getf(d, "h", 1.0)
    Mz    = geti(d, "Mz", 0)
    L     = haskey(d, "LperN") ? getf(d, "LperN", 0.0) * N : getf(d, "L", 2π)
    do_k1 = getb(d, "k1", true)
    do_ch = getb(d, "channel", false)
    do_ws = getb(d, "wsym", false)
    savegs = getb(d, "savegs", false)
    do_rn  = getb(d, "renorm", true)
    outfile = get(d, "outfile", @sprintf("results/N%d_k%d_r%.4f.csv", N, kc, r))

    r < 2 || error("ratio = c0/c2 は 2 未満にしてください（一重項が引力）")
    if haskey(d, "c2")
        c2 = getf(d, "c2", 0.0)
    else
        c2 = getf(d, "u0", 8.0) / (2 - r)
    end
    c0 = r * c2

    outdir = dirname(outfile)
    isempty(outdir) || mkpath(outdir)
    stem = splitext(outfile)[1]
    logio = open(stem * ".log", "w")
    say(s) = (print(s); print(logio, s); flush(logio))

    rn = renormalize(c0, c2, L, h, kc)
    if !do_rn   # 裸の結合で計算：くりこみなし、接触補正因子は 1
        rn = (u0 = rn.u0, u2 = rn.u2, u0b = rn.u0, u2b = rn.u2, c0b = c0, c2b = c2, d0 = 1.0, d2 = 1.0)
    end
    E2_ring = ring_two_body_energy(rn.u0, L, h)     # 環上の厳密な 2 粒子（一重項）エネルギー
    say(@sprintf("=== ed_scan  %s ===\n", Dates.format(now(), "yyyy-mm-dd HH:MM:SS")))
    say(@sprintf("N=%d kmax=%d L=%.6f h=%.3f Mz=%d  ratio=c0/c2=%.6f  renorm=%s\n", N, kc, L, h, Mz, r, do_rn))
    say(@sprintf("物理: c0=%.6f c2=%.6f  u0=%.6f u2=%.6f  L/a0=%.3f\n",
                 c0, c2, rn.u0, rn.u2, rn.u0 < 0 ? L * abs(rn.u0) / (4h) : NaN))
    say(@sprintf("裸  : c0b=%.6f c2b=%.6f  u0b=%.6f u2b=%.6f  du0b/du0=%.6f du2b/du2=%.6f\n",
                 rn.c0b, rn.c2b, rn.u0b, rn.u2b, rn.d0, rn.d2))

    # --- N = 2（基準）
    t0 = time()
    s2 = solve_sector(2, kc, L, h, rn.c0b, rn.c2b, 0, 0; nev = 1)
    E2 = s2.vals[1]
    say(@sprintf("N=2: E2=%.10f  (環上の厳密解 = %.10f, renorm=true なら一致)  [%.1f s]\n", E2, E2_ring, time() - t0))

    # --- N, K = 0
    t0 = time()
    s0 = solve_sector(N, kc, L, h, rn.c0b, rn.c2b, Mz, 0; nev = 2)
    E0 = s0.vals[1]
    E1 = length(s0.vals) >= 2 ? s0.vals[2] : NaN
    say(@sprintf("N=%d K=0: dim=%d E0=%.10f E1=%.10f  [%.1f s]\n", N, s0.dim, E0, E1, time() - t0))

    # --- 密度相関
    t0 = time()
    rho2_q = compute_rho2_fast(s0.gs, s0.basis, s0.index, kc)
    ds = density_summary(rho2_q, kc, L, N)
    pw = pair_weights_q0(s0.gs, s0.basis, s0.index, kc, N)
    say(@sprintf("gρ(0)=%.6f gρ(L/2)=%.6f x_half=%.4f x(gρ=1)=%.4f  W0=%.6f W2=%.6f F=%.4f  m1=%.5f m2=%.5f  [%.1f s]\n",
                 ds.g0, ds.gL2, ds.xhalf, ds.xone, pw.W0, pw.W2, pw.F, ds.m1, ds.m2, time() - t0))

    # --- K = 1（回転子判定）
    EK1 = NaN
    if do_k1
        t0 = time()
        s1 = solve_sector(N, kc, L, h, rn.c0b, rn.c2b, Mz, 1; nev = 1)
        EK1 = s1.vals[1]
        say(@sprintf("N=%d K=1: dim=%d EK1=%.10f  [%.1f s]\n", N, s1.dim, EK1, time() - t0))
    end
    rotor = h * (2π / L)^2 / N                     # ħ²/(2 N m R²)
    rotor_ratio = (EK1 - E0) / rotor

    # --- チャネル別相関（任意）
    g0g2_raw = NaN; g0g2_corr = NaN
    if do_ch
        t0 = time()
        rho2_full = compute_rho2_full(s0.gs, s0.basis, s0.index, kc)
        chan = eval_channel_correlation(rho2_full, rho2_q, kc, L, N, stem * "_channel.txt"; logio = logio)
        ix0 = (length(chan.x) + 1) ÷ 2
        g0g2_raw = chan.g0[ix0] / chan.g2[ix0]
        g0g2_corr = g0g2_raw * rn.d0 / rn.d2
        say(@sprintf("g0(0)/g2(0): 補正前 %.6f  補正後 %.6f  [%.1f s]\n", g0g2_raw, g0g2_corr, time() - t0))
    end

    # --- w_sym（任意）
    wsym = NaN
    if do_ws
        t0 = time()
        Cmat = build_spin_casimir(s0.basis, s0.index, 2kc + 1, N)
        wsym = eval_wsym(Cmat, s0.gs, N; logio = logio)
        say(@sprintf("w_sym = %.8f  [%.1f s]\n", wsym, time() - t0))
    end

    # --- 基底状態の保存（忠実度感受率用）
    if savegs
        serialize(stem * "_gs.jls", Dict("N" => N, "kmax" => kc, "L" => L, "ratio" => r,
                                           "c0" => c0, "c2" => c2, "dim" => s0.dim, "gs" => s0.gs))
    end

    dE = E0 - (N / 2) * E2
    header = "N,kmax,L,ratio,c0,c2,u0,u2,c0b,c2b,du0b,du2b,E2,E0,E1,gap,dE,dE_per_dimer," *
             "EK1,dEK1,rotor,rotor_ratio,grho0,grhoL2,x_half,x_grho1,W0,W2,F,g0g2_raw,g0g2_corr,wsym,m1,m2"
    vals = (N, kc, L, r, c0, c2, rn.u0, rn.u2, rn.c0b, rn.c2b, rn.d0, rn.d2, E2, E0, E1, E1 - E0,
            dE, dE / (N / 2), EK1, EK1 - E0, rotor, rotor_ratio, ds.g0, ds.gL2, ds.xhalf, ds.xone,
            pw.W0, pw.W2, pw.F, g0g2_raw, g0g2_corr, wsym, ds.m1, ds.m2)
    open(outfile, "w") do io
        println(io, header)
        println(io, join((v isa Integer ? string(v) : @sprintf("%.10g", v) for v in vals), ","))
    end
    say(@sprintf("ΔE = E0 - (N/2)E2 = %.10f   (EK1-E0)/rotor = %.6f\n", dE, rotor_ratio))
    say("→ " * outfile * "\n")
    close(logio)
end

main(ARGS)
