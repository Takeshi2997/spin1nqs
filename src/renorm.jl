module Renorm

using Printf

export pair_kinetic, ring_two_body_energy, bare_coupling, dbare_du, renormalize,
       couplings_from_u0_ratio, resolve_system_params, resolved_dict, print_system_summary

# ============================================================
# 運動量切断に対する接触相互作用のくりこみ
#   exacts/ed_scan.jl と完全同一のアルゴリズム・規約（Float64 で計算）
#   規約: H = Σ_l h (2πl/L)² n_l + (1/2L) Σ (c0 δ + c1 F·F) a† a† a a
#         u0 = c0 - 2 c1 (一重項 S=0 チャネル), u2 = c0 + c1 (五重項 S=2 チャネル)
# ============================================================

"""対 (ℓ, -ℓ) の相対運動エネルギー ε_ℓ = 2h (2πℓ/L)²"""
pair_kinetic(l::Integer, L::Float64, h::Float64) = 2h * (2π * l / L)^2

"""1 変数の二分法（f(a) と f(b) の符号が異なること）"""
function bisect(f, a::Float64, b::Float64; tol::Float64 = 1e-15, maxit::Int = 300)
    fa = f(a)
    for _ in 1:maxit
        m = (a + b) / 2
        fm = f(m)
        if sign(fm) == sign(fa)
            a = m
            fa = fm
        else
            b = m
        end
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
    if u < 0.0
        κ = bisect(k -> k * tanh(k * L / 2) - abs(u) / (4h), 1e-14, abs(u) / (4h) + 10.0 / L)
        return -2h * κ^2
    else
        k = bisect(k -> k * tan(k * L / 2) - u / (4h), 1e-14, (π / L) * (1.0 - 1e-14))
        return 2h * k^2
    end
end

"""
物理的なチャネル結合 u から裸の結合 u_bare を求める。
切断空間 |ℓ| ≤ kc の 2 粒子固有値条件に環上の厳密な 2 粒子エネルギー E を代入:
    u_b = -L / Σ_{|ℓ|≤kc} 1 / (ε_ℓ - E)
"""
function bare_coupling(u::Float64, L::Float64, h::Float64, kc::Int)
    u == 0.0 && return 0.0
    E = ring_two_body_energy(u, L, h)
    return -L / sum(1.0 / (pair_kinetic(l, L, h) - E) for l in -kc:kc)
end

"""接触の補正因子 du_bare/du（数値微分。u ≈ 0 では 1）"""
function dbare_du(u::Float64, L::Float64, h::Float64, kc::Int)
    δ = 1e-6 * max(abs(u), 1.0)
    abs(u) <= 2δ && return 1.0
    return (bare_coupling(u + δ, L, h, kc) - bare_coupling(u - δ, L, h, kc)) / (2δ)
end

"""
物理結合 (c0, c1) を切断 kc・周長 L・運動エネルギー係数 h に合わせて
裸の結合 (c0b, c1b) へ変換する（スピン 1 の一重項 u0・五重項 u2 を独立にくりこむ）。
"""
function renormalize(c0::Real, c1::Real, L::Real, h::Real, kc::Int)
    c0f = Float64(c0)
    c1f = Float64(c1)
    Lf  = Float64(L)
    hf  = Float64(h)
    u0  = c0f - 2.0 * c1f
    u2  = c0f + c1f
    u0b = bare_coupling(u0, Lf, hf, kc)
    u2b = bare_coupling(u2, Lf, hf, kc)
    c1b = (u2b - u0b) / 3.0
    c0b = u2b - c1b
    d0  = dbare_du(u0, Lf, hf, kc)
    d2  = dbare_du(u2, Lf, hf, kc)
    return (u0 = u0, u2 = u2, u0b = u0b, u2b = u2b, c0b = c0b, c1b = c1b, d0 = d0, d2 = d2)
end

"""
ed_scan.jl の規約（U0 = |u0| = (2 - r) c1 > 0, r = c0 / c1 < 2）から
物理結合 (c0, c1) を求める。
"""
function couplings_from_u0_ratio(U0::Real, ratio::Real)
    U0f = Float64(U0)
    rf  = Float64(ratio)
    rf < 2.0 || error("ratio = c0/c1 は 2 未満にしてください（現在: $rf）")
    c1 = U0f / (2.0 - rf)
    c0 = rf * c1
    return (c0 = c0, c1 = c1)
end

"""
TOML の [system] テーブルから系のパラメータと（必要なら）くりこみ済み裸結合を解決する。

対応キー（[system]）:
  - k_max, n_particles, hbar2_over_2m (必須)
  - L_box: 環周長（数値または "2pi"）。未指定なら L_per_N * N、それも未指定なら旧規約 N * (2π/4)
  - L_per_N: 1 粒子あたりの周長（L_box 未指定時に使用）
  - u0 & ratio: 両方指定されていれば U0 = u0, r = ratio から c1 = U0/(2-r), c0 = r*c1 を計算
  - c0, c1: 物理結合定数（u0 & ratio 未指定時に使用）
  - renorm: true なら 2 体くりこみで (c0b, c1b) を算出（未指定時は後方互換のため false）
  - target_Mz: 総磁化（既定 0）
  - target_P: 総運動量セクター（整数角運動量、既定 0）
"""
function resolve_system_params(sys_config::AbstractDict)
    k_max = Int(sys_config["k_max"])
    n_particles = Int(sys_config["n_particles"])
    hbar2_over_2m = Float64(sys_config["hbar2_over_2m"])
    target_Mz = Int(get(sys_config, "target_Mz", 0))
    target_P  = Int(get(sys_config, "target_P", 0))

    L_box = if haskey(sys_config, "L_box")
        v = sys_config["L_box"]
        if v isa AbstractString && lowercase(strip(v)) == "2pi"
            Float64(2π)
        else
            Float64(v)
        end
    elseif haskey(sys_config, "L_per_N")
        Float64(sys_config["L_per_N"]) * n_particles
    else
        # 旧設定（L_box 未記載）との後方互換
        n_particles * Float64(2π / 4)
    end

    c0, c1 = if haskey(sys_config, "u0") && haskey(sys_config, "ratio")
        cc = couplings_from_u0_ratio(sys_config["u0"], sys_config["ratio"])
        (cc.c0, cc.c1)
    else
        (Float64(sys_config["c0"]), Float64(sys_config["c1"]))
    end

    renorm = Bool(get(sys_config, "renorm", false))
    rn = if renorm
        renormalize(c0, c1, L_box, hbar2_over_2m, k_max)
    else
        u0 = c0 - 2.0 * c1
        u2 = c0 + c1
        (u0 = u0, u2 = u2, u0b = u0, u2b = u2, c0b = c0, c1b = c1, d0 = 1.0, d2 = 1.0)
    end

    E2_ring = ring_two_body_energy(rn.u0, L_box, hbar2_over_2m)
    ratio = c1 == 0.0 ? NaN : c0 / c1

    return (
        k_max = k_max,
        n_particles = n_particles,
        L_box = L_box,
        hbar2_over_2m = hbar2_over_2m,
        target_Mz = target_Mz,
        target_P = target_P,
        renorm = renorm,
        c0 = c0,
        c1 = c1,
        ratio = ratio,
        u0 = rn.u0,
        u2 = rn.u2,
        c0b = rn.c0b,
        c1b = rn.c1b,
        u0b = rn.u0b,
        u2b = rn.u2b,
        d0 = rn.d0,
        d2 = rn.d2,
        E2_ring = E2_ring,
    )
end

"""解決済みパラメータを保存用 config.toml の [resolved] セクション用 Dict に変換する"""
function resolved_dict(sp)
    d = Dict{String, Any}(
        "L_box"   => sp.L_box,
        "renorm"  => sp.renorm,
        "target_P" => sp.target_P,
        "c0"      => sp.c0,
        "c1"      => sp.c1,
        "u0"      => sp.u0,
        "u2"      => sp.u2,
        "c0b"     => sp.c0b,
        "c1b"     => sp.c1b,
        "u0b"     => sp.u0b,
        "u2b"     => sp.u2b,
        "du0b"    => sp.d0,
        "du2b"    => sp.d2,
        "E2_ring" => sp.E2_ring,
    )
    if isfinite(sp.ratio)
        d["ratio"] = sp.ratio
    end
    return d
end

"""物理結合・裸結合・環上 2 体エネルギーのサマリーを出力する"""
function print_system_summary(io::IO, sp)
    @printf(io, "N=%d k_max=%d L_box=%.6f h=%.3f target_Mz=%d target_P=%d renorm=%s\n",
            sp.n_particles, sp.k_max, sp.L_box, sp.hbar2_over_2m, sp.target_Mz, sp.target_P, sp.renorm)
    ratio_str = isfinite(sp.ratio) ? @sprintf("%.6f", sp.ratio) : "NaN"
    la0 = sp.u0 < 0.0 ? sp.L_box * abs(sp.u0) / (4.0 * sp.hbar2_over_2m) : NaN
    @printf(io, "物理: c0=%.6f c1=%.6f (ratio=%s)  u0=%.6f u2=%.6f  L/a0=%.3f\n",
            sp.c0, sp.c1, ratio_str, sp.u0, sp.u2, la0)
    @printf(io, "裸  : c0b=%.6f c1b=%.6f  u0b=%.6f u2b=%.6f  du0b/du0=%.6f du2b/du2=%.6f  E2_ring=%.8f\n",
            sp.c0b, sp.c1b, sp.u0b, sp.u2b, sp.d0, sp.d2, sp.E2_ring)
end

end # module Renorm
