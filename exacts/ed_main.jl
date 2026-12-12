using SparseArrays
using LinearAlgebra
using KrylovKit
using Printf
using TOML
using CUDA
using Random
using ComponentArrays
using Dates

include("exact_hamiltonian.jl")
using .Exact

function main()
    @printf("=== スピン1ボソン 厳密対角化 ===\n")
    k_max = 16
    n_modes = 2 * k_max + 1
    n_particles = 2
    L_box = 2 * π
    hbar2_over_2m = 1.0
    c0 = 0.0
    c1 = 2.0
    target_Mz = 0
    target_P = 0
    constrain_P = true

    @inline cell_index(m, s) = (s - 1) * n_modes + m

    params = SystemParams(k_max, n_modes, L_box, hbar2_over_2m, c0, c1)

    dirname = "../data/" * Dates.format(now(), "yyyymmdd") * "_exact"
    mkpath(dirname)
    tag = "N$(n_particles)_k$(k_max)_c0$(c0)_c1$(c1)_Mz$(target_Mz)_P$(target_P)_L$(@sprintf("%.3f", L_box))"
    density_file    = dirname * "/density_correlation_" * tag * ".txt"
    channel_file    = dirname * "/channel_correlation_" * tag * ".txt"
    logfilename = dirname * "/log_" * tag * ".txt"

    f = open(logfilename, "w")
    @printf(f, "k_max = %d (モード数 %d), N = %d\n", k_max, n_modes, n_particles)
    @printf(f, "c0 = %.4e, c1 = %.4e, hbar2/2m = %.4f\n", c0, c1, hbar2_over_2m)

    print("基底を列挙中... "); flush(stdout)
    t0 = time()
    basis = enumerate_basis(n_particles, n_modes, k_max, target_Mz, target_P, constrain_P)
    dim = length(basis)
    @printf("完了 (%.1f 秒)\n", time() - t0)
    @printf(f, "セクター次元: %d\n\n", dim)

    index = Dict{Vector{UInt128}, Int}()
    sizehint!(index, dim)
    for (i, occ) in enumerate(basis)
        index[occ] = i
    end

    print("ハミルトニアンを構築中...\n"); flush(stdout)
    t0 = time()
    H = build_hamiltonian(basis, index, params)
    @printf("完了 (%.1f 秒)\n", time() - t0)
    herm = maximum(abs.(H - transpose(H)))
    @printf("エルミート性: max|H - Hᵀ| = %.3e %s\n\n", herm, herm < 1e-10 ? "(OK)" : "(NG!)")

    print("Lanczos で基底状態を計算中...\n"); flush(stdout)
    t0 = time()
    vals, vecs, info = eigsolve(H, dim, 2, :SR;
                                issymmetric = true, krylovdim = 60,
                                maxiter = 500, tol = 1e-12)
    @printf("完了 (%.1f 秒, 収束: %s)\n\n", time() - t0,
            info.converged >= 2 ? "OK" : "不十分")

    @printf(f, "基底エネルギー   E0 = %.10f\n", vals[1])
    length(vals) >= 2 &&
        @printf(f, "第1励起          E1 = %.10f  (gap = %.6f)\n", vals[2], vals[2] - vals[1])

    gs = vecs[1]
    gs ./= norm(gs)

    sec = Dict{NTuple{3,Int}, Float64}()
    for (i, occ) in enumerate(basis)
        ns = ntuple(s -> sum(Int(occ[cell_index(m, s)]) for m in 1:n_modes), 3)
        sec[ns] = get(sec, ns, 0.0) + abs2(gs[i])
    end
    @printf(f, "\n基底状態の (N₋₁, N₀, N₊₁) 分布 (上位10件):\n")
    for (ns, w) in first(sort(collect(sec), by = x -> -x[2]), 10)
        w > 1e-6 && @printf(f, "  %s : %.6f\n", ns, w)
    end

    print("ρ₂(q) を計算中... "); flush(stdout)
    t0 = time()
    rho2_q = compute_rho2_fast(gs, basis, index, k_max)
    @printf("完了 (%.1f 秒)\n", time() - t0)

    eval_density_correlation(rho2_q, k_max, L_box, n_particles, density_file; logio = f)

    print("ρ₂ (スピン交換込み) を計算中... "); flush(stdout)
    t0 = time()
    rho2_full = compute_rho2_full(gs, basis, index, k_max)
    @printf("完了 (%.1f 秒)\n", time() - t0)

    channel_file = dirname * "/channel_correlation_" * tag * ".txt"
    chan = eval_channel_correlation(rho2_full, rho2_q, k_max, L_box, n_particles, channel_file; logio = f)

    print("w_sym を計算中... "); flush(stdout)
    t0 = time()
    Cmat = build_spin_casimir(basis, index, n_modes, n_particles)
    @printf("Casimir 行列 完了 (%.1f 秒)\n", time() - t0)
    eval_wsym(Cmat, gs, n_particles; W = chan.W, logio = f)

    close(f)

    return vals[1]
end

"""
compute_rho2 と同じ量を計算する高速版:
rho2_q[qi, s1, s2] = Σ_{m1,m2} ⟨a†_{m1+q,s1} a†_{m2-q,s2} a_{m2,s2} a_{m1,s1}⟩

消滅させるモードを「占有されているセル」に限るので、1基底あたりの計算量が
9·n_q·n_modes² から (占有セル数)²·n_q（高々 N²·n_q）に減る。項の集合と演算子の順序は
旧版と同じ（消滅 m1 → m2、生成 m2-q → m1+q）。
"""
function compute_rho2_fast(gs::Vector{Float64}, basis, index, k_max)
    n_modes = 2k_max + 1
    q_range = -2 * k_max : 2 * k_max
    rho2_q = zeros(ComplexF64, length(q_range), 3, 3)
    cell(m, s) = (s - 1) * n_modes + m
    occ = similar(basis[1])
    occupied = Int[]

    for (j, occ_j) in enumerate(basis)
        cj = gs[j]
        abs(cj) < 1e-14 && continue

        empty!(occupied)
        for c in eachindex(occ_j)
            occ_j[c] > 0 && push!(occupied, c)
        end
        copyto!(occ, occ_j)

        for i1 in occupied, i2 in occupied
            n1 = Int(occ_j[i1])
            n2 = Int(occ_j[i2]) - (i1 == i2 ? 1 : 0)     # 同じセルから2個消すとき
            n2 <= 0 && continue
            amp0 = sqrt(Float64(n1 * n2))
            s1, m1 = divrem(i1 - 1, n_modes) .+ 1
            s2, m2 = divrem(i2 - 1, n_modes) .+ 1

            occ[i1] -= 1; occ[i2] -= 1
            for (qi, q) in enumerate(q_range)
                m1n = m1 + q;  m2n = m2 - q
                (1 <= m1n <= n_modes && 1 <= m2n <= n_modes) || continue
                j2 = cell(m2n, s2); occ[j2] += 1; amp = amp0 * sqrt(Float64(occ[j2]))
                j1 = cell(m1n, s1); occ[j1] += 1; amp *= sqrt(Float64(occ[j1]))
                i = get(index, occ, 0)
                i != 0 && (rho2_q[qi, s1, s2] += gs[i] * cj * amp)
                occ[j1] -= 1; occ[j2] -= 1                 # 元に戻す
            end
            occ[i1] += 1; occ[i2] += 1
        end
    end
    return rho2_q
end

"""
実空間の密度相関（任意の F, M_z セクターで有効。回転対称性は使わない）。

rho2_q は正規順序の量なので、自己相関（δ(x) 項）の引き算は不要。
フーリエ変換の約束は eval_space_correlation と同じ（ψ(x) = L^{-1/2} Σ_k a_k e^{ikx}）。

出力ファイルの列（G は文書の定義そのもの。旧版の Cd = L·Gρ、g2_nn = gρ·(N-1)/N）:
  x, θ = x/R,
  Gρ(x)  = ⟨:ρ(x) ρ(0):⟩,
  gρ(x)  = Gρ / (N(N-1)/L²)            （無相関で 1、角度平均がちょうど 1）
  Gzz(x) = ⟨:F_z(x) F_z(0):⟩,
  n_ab(x) = ⟨:ρ_a(x) ρ_b(0):⟩  （a,b = 1,2,3 ↔ m = -1,0,+1、9 成分）
"""
function eval_density_correlation(rho2_q, k_max, L_box, n_particles, filename;
                                  nx::Int = 1001, logio = nothing)
    q_range = -2k_max : 2k_max
    q0 = 2k_max + 1
    N  = n_particles
    R  = L_box / (2π)
    mz = (-1.0, 0.0, 1.0)

    # --- チェック 1: 対の総数（q = 0 成分）
    npairs = real(sum(rho2_q[q0, :, :]))
    # --- チェック 2: 実数性（実の基底状態なら虚部はゼロ）
    maximag = maximum(abs.(imag.(rho2_q)))

    x = collect(range(-L_box / 2, L_box / 2, length = nx))
    k = (2π / L_box) .* collect(q_range)
    W = cis.(-(x * k'))                          # nx × nq
    toX(v) = real.(W * v) ./ L_box^2              # ⟨:ρ_a(x) ρ_b(0):⟩（L 倍しない）

    n = Array{Float64}(undef, nx, 3, 3)
    for a in 1:3, b in 1:3
        n[:, a, b] = toX(rho2_q[:, a, b])
    end
    Gρ  = dropdims(sum(n, dims = (2, 3)), dims = (2, 3))
    Gzz = zeros(nx)
    for a in 1:3, b in 1:3
        Gzz .+= (mz[a] * mz[b]) .* n[:, a, b]
    end
    gρ = Gρ ./ (N * (N - 1) / L_box^2)

    # --- チェック 3: x ↔ -x の対称性（並進対称性から Gρ は常に偶関数）
    asym = maximum(abs.(Gρ .- reverse(Gρ)))

    msg = @sprintf("""密度相関のチェック:
      Σ_ab ρ₂(q=0)   = %.10f  (N(N-1) = %d)
      max|Im ρ₂(q)|  = %.3e
      max|Gρ(x)-Gρ(-x)| = %.3e
      gρ(0) = %.6f, gρ(L/2) = %.6f, gρ(L/2)/gρ(0) = %.6f
    """, npairs, N * (N - 1), maximag, asym,
         gρ[(nx + 1) ÷ 2], gρ[end], gρ[end] / gρ[(nx + 1) ÷ 2])
    print(msg)
    logio === nothing || print(logio, msg)

    open(filename, "w") do io
        @printf(io, "x, theta, G_rho, g_rho, G_zz")
        for a in 1:3, b in 1:3
            @printf(io, ", n%d%d", a, b)
        end
        @printf(io, "\n")
        for ix in 1:nx
            @printf(io, "%.6f, %.6f, %.10e, %.10e, %.10e",
                    x[ix], x[ix] / R, Gρ[ix], gρ[ix], Gzz[ix])
            for a in 1:3, b in 1:3
                @printf(io, ", %.10e", n[ix, a, b])
            end
            @printf(io, "\n")
        end
    end
    return (x = x, n = n, Gρ = Gρ, gρ = gρ, Gzz = Gzz)
end

"""
スピンを入れ替える成分まで含めた二体相関（正規順序）:
rho2_full[qi, a, b, c, d] = Σ_{m1,m2} ⟨a†_{m1+q,a} a†_{m2-q,b} a_{m2,d} a_{m1,c}⟩

a, c は位置 x 側の原子、b, d は位置 0 側の原子のスピン（s = 1,2,3 ↔ m = -1,0,+1）。
M_z 保存から a + b = c + d の成分だけが残る。a = c, b = d の成分は compute_rho2 と同じ。
"""
function compute_rho2_full(gs::Vector{Float64}, basis, index, k_max)
    n_modes = 2k_max + 1
    q_range = -2k_max : 2k_max
    rho2 = zeros(ComplexF64, length(q_range), 3, 3, 3, 3)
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
            c, m1 = divrem(i1 - 1, n_modes) .+ 1     # 消す原子 (x 側) のスピン c
            d, m2 = divrem(i2 - 1, n_modes) .+ 1     # 消す原子 (0 側) のスピン d

            occ[i1] -= 1; occ[i2] -= 1
            for (qi, q) in enumerate(q_range)
                m1n = m1 + q;  m2n = m2 - q
                (1 <= m1n <= n_modes && 1 <= m2n <= n_modes) || continue
                for a in 1:3
                    b = c + d - a                     # M_z 保存
                    (1 <= b <= 3) || continue
                    j2 = cell(m2n, b); occ[j2] += 1; amp = amp0 * sqrt(Float64(occ[j2]))
                    j1 = cell(m1n, a); occ[j1] += 1; amp *= sqrt(Float64(occ[j1]))
                    i = get(index, occ, 0)
                    i != 0 && (rho2[qi, a, b, c, d] += gs[i] * cj * amp)
                    occ[j1] -= 1; occ[j2] -= 1
                end
            end
            occ[i1] += 1; occ[i2] += 1
        end
    end
    return rho2
end

"""
2粒子スピン空間の縮約行列 M[a,b,c,d] = ⟨ab|M|cd⟩。
スピンの並びはコードと同じ s = 1,2,3 ↔ m = -1,0,+1。
f₊ の行列要素は +√2（Condon–Shortley）。このとき一重項は a₀² - 2a₊₁a₋₁。
"""
function spin_matrices_s()
    sv = zeros(3, 3)
    sv[2, 2] = 1.0; sv[3, 1] = -1.0; sv[1, 3] = -1.0       # 一重項 (m₁,m₂) = (0,0),(+1,-1),(-1,+1)
    fz = Diagonal([-1.0, 0.0, 1.0])
    fp = zeros(3, 3); fp[2, 1] = sqrt(2.0); fp[3, 2] = sqrt(2.0)   # m → m+1
    fm = permutedims(fp)

    Id = zeros(3, 3, 3, 3); P0 = similar(Id); Psym = similar(Id); FF = similar(Id)
    for a in 1:3, b in 1:3, c in 1:3, d in 1:3
        Id[a, b, c, d]   = (a == c && b == d)
        P0[a, b, c, d]   = sv[a, b] * sv[c, d] / 3
        Psym[a, b, c, d] = ((a == c && b == d) + (a == d && b == c)) / 2
        FF[a, b, c, d]   = fz[a, c] * fz[b, d] + (fp[a, c] * fm[b, d] + fm[a, c] * fp[b, d]) / 2
    end
    return (I = Id, P0 = P0, P2 = Psym .- P0, FF = FF)
end

"""
チャネル別の対相関 G_S(x)（S = 0, 1, 2）とスピン相関 G_FF(x)。任意の F セクターで有効。

  G_S(x) = Σ ⟨ab|P_S|cd⟩ ⟨ψ†_a(x) ψ†_b(0) ψ_d(0) ψ_c(x)⟩
  g_S(x) = G_S(x) / (W_S/L²)、W_S = Σ_{i≠j} ⟨P_S^{(ij)}⟩（q = 0 成分から厳密に求まる）

出力ファイルの列: x, θ, Gρ, G0, G1, G2, G_FF, gρ, g0, g2
"""
function eval_channel_correlation(rho2_full, rho2_q, k_max, L_box, n_particles, filename;
                                  nx::Int = 1001, logio = nothing)
    q_range = -2k_max : 2k_max
    nq = length(q_range)
    q0 = 2k_max + 1
    N  = n_particles
    R  = L_box / (2π)
    M  = spin_matrices_s()

    # --- q 空間で先に縮約する
    contract(Mat) = [sum(Mat .* view(rho2_full, qi, :, :, :, :)) for qi in 1:nq]
    vρ, v0, v2, vFF = contract(M.I), contract(M.P0), contract(M.P2), contract(M.FF)

    Wρ, W0, W2, WFF = real(vρ[q0]), real(v0[q0]), real(v2[q0]), real(vFF[q0])
    W1 = Wρ - W0 - W2
    FFp1 = WFF + 2N                                   # ⟨F²⟩ = F(F+1)
    Fest = (-1 + sqrt(max(1 + 4FFp1, 0.0))) / 2

    # --- 実空間へ
    x = collect(range(-L_box / 2, L_box / 2, length = nx))
    k = (2π / L_box) .* collect(q_range)
    Wm = cis.(-(x * k'))
    toX(v) = real.(Wm * v) ./ L_box^2
    Gρ, G0, G2, GFF = toX(vρ), toX(v0), toX(v2), toX(vFF)
    G1 = Gρ .- G0 .- G2

    safe_norm(G, W) = abs(W) > 1e-10 ? G ./ (W / L_box^2) : fill(NaN, length(G))
    gρ, g0, g2 = safe_norm(Gρ, Wρ), safe_norm(G0, W0), safe_norm(G2, W2)

    ix0 = (nx + 1) ÷ 2                                # x = 0
    # --- チェック
    diag_diff = maximum(abs(rho2_full[qi, a, b, a, b] - rho2_q[qi, a, b])
                        for qi in 1:nq, a in 1:3, b in 1:3)
    alg_diff  = maximum(abs.(GFF .- (-2 .* G0 .- G1 .+ G2)))
    maximag   = maximum(abs.(imag.(rho2_full)))

    io = IOBuffer()
    @printf(io, "チャネル別相関のチェック:\n")
    @printf(io, "  対角成分と compute_rho2 の差      = %.3e\n", diag_diff)
    @printf(io, "  max|Im ρ₂|                         = %.3e\n", maximag)
    @printf(io, "  G_FF と -2G0-G1+G2 の差            = %.3e\n", alg_diff)
    @printf(io, "  W_ρ = %.8f (N(N-1) = %d)\n", Wρ, N * (N - 1))
    @printf(io, "  W0 = %.8f, W1 = %.8f, W2 = %.8f\n", W0, W1, W2)
    @printf(io, "  ⟨F²⟩ = %.8f  →  F ≈ %.6f\n", FFp1, Fest)
    @printf(io, "  G1(0) = %.3e  (Gρ(0) = %.6e)\n", G1[ix0], Gρ[ix0])

    # F = 0 なら、スピン対角の成分だけから求めた値と照合（一重項の符号の約束の検査）
    if abs(FFp1) < 1e-6
        n22 = toX(rho2_q[:, 2, 2])                    # (m,m) = (0,0)
        n33 = toX(rho2_q[:, 3, 3])                    # (m,m) = (+1,+1)
        d2 = maximum(abs.(G2 .- 5 .* n33))
        d0 = maximum(abs.(G0 .- (3 .* n22 .- 2 .* n33)))
        @printf(io, "  [F=0] G2 と 5n₊₊ の差 = %.3e, G0 と 3n₀₀-2n₊₊ の差 = %.3e\n", d2, d0)
    end
    @printf(io, "  接触: gρ(0) = %.6f, g0(0) = %.6f, g2(0) = %.6f, g0(0)/g2(0) = %.6f\n",
            gρ[ix0], g0[ix0], g2[ix0], g0[ix0] / g2[ix0])
    msg = String(take!(io))
    print(msg)
    logio === nothing || print(logio, msg)

    open(filename, "w") do fio
        @printf(fio, "x, theta, G_rho, G0, G1, G2, G_FF, g_rho, g0, g2\n")
        for ix in 1:nx
            @printf(fio, "%.6f, %.6f, %.10e, %.10e, %.10e, %.10e, %.10e, %.10e, %.10e, %.10e\n",
                    x[ix], x[ix] / R, Gρ[ix], G0[ix], G1[ix], G2[ix], GFF[ix],
                    gρ[ix], g0[ix], g2[ix])
        end
    end
    return (x = x, Gρ = Gρ, G0 = G0, G1 = G1, G2 = G2, GFF = GFF,
            gρ = gρ, g0 = g0, g2 = g2, W = (ρ = Wρ, S0 = W0, S1 = W1, S2 = W2), F = Fest)
end

"""
スピンの U(3) 生成子 E_ab = Σ_ℓ a†_{ℓa} a_{ℓb} の Casimir 演算子
    Ĉ = Σ_ab E_ab E_ba = 3N + X,   X = Σ_{ab} Σ_{ℓℓ'} a†_{ℓa} a†_{ℓ'b} a_{ℓ'a} a_{ℓb}
をセクター内の疎行列として作る。X は「2原子のスピンを入れ替える」二体演算子
（第一量子化で Σ_{i≠j} のスピン交換）で、運動量と M_z を保存するので中間状態がセクターの外に出ない。
固有値はヤング図 λ に対して Σ_i λ_i(λ_i + 4 - 2i)、最大は [N] の N(N+2)。
"""
function build_spin_casimir(basis, index, n_modes, n_particles)
    dim = length(basis)
    cell(m, s) = (s - 1) * n_modes + m
    Is = Int[]; Js = Int[]; Vs = Float64[]
    occ = similar(basis[1])
    occupied = Int[]

    for (j, occ_j) in enumerate(basis)
        empty!(occupied)
        for cc in eachindex(occ_j)
            occ_j[cc] > 0 && push!(occupied, cc)
        end
        copyto!(occ, occ_j)
        for i1 in occupied, i2 in occupied
            n1 = Int(occ_j[i1])
            n2 = Int(occ_j[i2]) - (i1 == i2 ? 1 : 0)
            n2 <= 0 && continue
            s1, m1 = divrem(i1 - 1, n_modes) .+ 1
            s2, m2 = divrem(i2 - 1, n_modes) .+ 1
            # a_{(m1,s1)} a_{(m2,s2)} を消して a†_{(m1,s2)} a†_{(m2,s1)} を作る（スピンの入れ替え）
            occ[i1] -= 1; occ[i2] -= 1
            amp = sqrt(Float64(n1 * n2))
            ja = cell(m1, s2); occ[ja] += 1; amp *= sqrt(Float64(occ[ja]))
            jb = cell(m2, s1); occ[jb] += 1; amp *= sqrt(Float64(occ[jb]))
            i = get(index, occ, 0)
            if i != 0
                push!(Is, i); push!(Js, j); push!(Vs, amp)
            end
            occ[jb] -= 1; occ[ja] -= 1
            occ[i1] += 1; occ[i2] += 1
        end
    end
    X = sparse(Is, Js, Vs, dim, dim)                 # 重複は自動で足される
    return X + (3.0 * n_particles) * sparse(I, dim, dim)
end

"""N 個のボソンのスピン部分に現れるヤング図（3行以下）と Casimir の値"""
function young_casimir_table(N)
    tab = Tuple{NTuple{3,Int}, Int}[]
    for λ1 in N:-1:0, λ2 in min(λ1, N - λ1):-1:0
        λ3 = N - λ1 - λ2
        (0 <= λ3 <= λ2) || continue
        Cλ = λ1 * (λ1 + 2) + λ2 * λ2 + λ3 * (λ3 - 2)
        push!(tab, ((λ1, λ2, λ3), Cλ))
    end
    return tab
end

"""
w_sym = ⟨ψ|P_[N]|ψ⟩ を Lanczos で求める。

Ĉ の固有値は少数の整数に縮退しているので、ψ から作った Krylov 空間は
「ψ が成分を持つ固有値の数」の次元で厳密に閉じる（β → 0 で打ち切り）。
三重対角行列の固有ベクトルの第1成分の二乗が、各固有値（ヤング図）への重みになる。

W に eval_channel_correlation の W を渡すと、和則 ⟨Ĉ⟩ = 3N + W0 - W1 + W2 で検算する。
"""
function eval_wsym(Cmat, gs, N; W = nothing, maxk::Int = 80, tol::Float64 = 1e-10,
                   logio = nothing)
    v = gs ./ norm(gs)
    V = [v]; α = Float64[]; β = Float64[]
    for _ in 1:maxk
        w = Cmat * V[end]
        push!(α, dot(V[end], w))
        for _ in 1:2                                  # 完全再直交化（2回）
            for u in V
                w .-= dot(u, w) .* u
            end
        end
        b = norm(w)
        b < tol && break
        push!(β, b); push!(V, w ./ b)
    end
    n  = length(α)
    Fe = eigen(SymTridiagonal(α, β[1:n-1]))
    θs, wts = Fe.values, abs2.(Fe.vectors[1, :])

    Ctop = N * (N + 2)
    wsym = sum(wts[k] for k in eachindex(θs) if abs(θs[k] - Ctop) < 1e-6 * Ctop; init = 0.0)
    Cexp = dot(v, Cmat * v)
    tab  = young_casimir_table(N)

    io = IOBuffer()
    @printf(io, "w_sym の計算 (Krylov 次元 %d):\n", n)
    @printf(io, "  固有値 C_λ      重み          ヤング図\n")
    for k in sortperm(θs, rev = true)
        wts[k] < 1e-12 && continue
        diagrams = [λ for (λ, Cλ) in tab if abs(Cλ - θs[k]) < 1e-6]
        @printf(io, "  %10.6f   %.10f   %s\n", θs[k], wts[k], join(string.(diagrams), " "))
    end
    @printf(io, "  Σ 重み = %.12f\n", sum(wts))
    @printf(io, "  ⟨Ĉ⟩ = %.10f\n", Cexp)
    if W !== nothing
        @printf(io, "  和則 3N + W0 - W1 + W2 = %.10f (差 %.3e)\n",
                3N + W.S0 - W.S1 + W.S2, Cexp - (3N + W.S0 - W.S1 + W.S2))
    end
    @printf(io, "  w_sym = %.10f   ([N] の Casimir = %d)\n", wsym, Ctop)
    msg = String(take!(io))
    print(msg)
    logio === nothing || print(logio, msg)
    return wsym
end

"""
rho2_q[qi, s1, s2] = Σ_{m1,m2} ⟨a†_{m1+q,s1} a†_{m2-q,s2} a_{m2,s2} a_{m1,s1}⟩,
qi = q + 2k_max + 1 (q ∈ -2k_max:2k_max, 単位 2π/L)
"""
function compute_rho2(gs::Vector{Float64}, basis, index, k_max)
    n_modes = 2k_max + 1
    q_range = -2k_max : 2k_max
    rho2_q = zeros(ComplexF64, length(q_range), 3, 3)
    cell(m, s) = (s - 1) * n_modes + m
    occ = zeros(UInt128, n_modes * 3)

    for (j, occ_j) in enumerate(basis)
        cj = gs[j]
        abs(cj) < 1e-14 && continue
        for s1 in 1:3, s2 in 1:3, (qi, q) in enumerate(q_range)
            for m1 in 1:n_modes, m2 in 1:n_modes
                m1n = m1 + q;  m2n = m2 - q
                (1 <= m1n <= n_modes && 1 <= m2n <= n_modes) || continue
                copyto!(occ, occ_j)
                i1 = cell(m1, s1)
                occ[i1] == 0 && continue
                amp = sqrt(Float64(occ[i1])); occ[i1] -= 1
                i2 = cell(m2, s2)
                occ[i2] == 0 && continue
                amp *= sqrt(Float64(occ[i2])); occ[i2] -= 1
                j2 = cell(m2n, s2); occ[j2] += 1; amp *= sqrt(Float64(occ[j2]))
                j1 = cell(m1n, s1); occ[j1] += 1; amp *= sqrt(Float64(occ[j1]))
                i = get(index, occ, 0)
                i == 0 && continue
                rho2_q[qi, s1, s2] += conj(gs[i]) * cj * amp
            end
        end
    end
    return rho2_q
end

"""前回の実空間相関 (C_ss', Cd, CFzFz, CnFz, g2)"""
function eval_space_correlation(rho2_q, k_max, L_box, n_particles, filename)
    q_range = -2 * k_max : 2 *k_max
    nq = length(q_range)
    q0 = 2 * k_max + 1
    fz = (-1.0, 0.0, 1.0)

    rho2_nn = zeros(ComplexF64, nq)
    rho2_FF = zeros(ComplexF64, nq)
    rho2_nF = zeros(ComplexF64, nq)
    for s1 in 1:3, s2 in 1:3
        @views rho2_nn .+= rho2_q[:, s1, s2]
        @views rho2_FF .+= (fz[s1] * fz[s2]) .* rho2_q[:, s1, s2]
        @views rho2_nF .+= fz[s2] .* rho2_q[:, s1, s2]
    end
    @printf("Σ_ss' ρ₂(0) = %.10f  (理論 N(N-1) = %d)\n",
            real(rho2_nn[q0]), n_particles * (n_particles - 1))

    x_grid = Float32.(range(-L_box/2, L_box/2, length=1000))
    k_list = Float32.((2 * π / L_box) .* q_range)
    W = exp.(-1.0f0im .* x_grid .* k_list')
    toX(v) = real.(W * v) ./ L_box^2

    C11 = toX(rho2_q[:, 1, 1]); C22 = toX(rho2_q[:, 2, 2]); C33 = toX(rho2_q[:, 3, 3])
    C12 = toX(rho2_q[:, 1, 2]); C23 = toX(rho2_q[:, 2, 3]); C31 = toX(rho2_q[:, 3, 1])
    Cnn = toX(rho2_nn) 

    open(filename, "w") do io
        @printf(io, "x, C11, C22, C33, C12, C23, C31, Cd\n")
        for ix in eachindex(x_grid)
            @printf(io, "%6.3f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f\n",
                    x_grid[ix], C11[ix], C22[ix], C33[ix], C12[ix], C23[ix], C31[ix], Cnn[ix])
        end
    end

    return nothing
end

main()