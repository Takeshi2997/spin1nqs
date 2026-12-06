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
    k_max = 5
    n_modes = 2 * k_max + 1
    n_particles = 5                 # 奇数 (N+1 粒子系)
    L_box = n_particles * 2 * π / 4
    hbar2_over_2m = 1.0
    c0 = 3.0
    c1 = 1.0
    target_Mz = 1                   # |N+1, S=1, M=1>
    target_P = 0
    constrain_P = true

    @inline cell_index(m, s) = (s - 1) * n_modes + m

    params = SystemParams(k_max, n_modes, L_box, hbar2_over_2m, c0, c1)

    dirname = "./data/" * Dates.format(now(), "yyyymmdd") * "_exact"
    mkpath(dirname)
    tag = "N$(n_particles)_k$(k_max)_c0$(c0)_c1$(@sprintf("%.3f", c1))_Mz$(target_Mz)_P$(target_P)_L$(@sprintf("%.3f", L_box))"
    filename    = dirname * "/space_correlation_" * tag * ".txt"
    qstarname   = dirname * "/spinon_charge_" * tag * ".txt"
    logfilename = dirname * "/log_" * tag * ".txt"

    f = open(logfilename, "w")
    @printf(f, "k_max = %d (モード数 %d), N = %d\n", k_max, n_modes, n_particles)
    @printf(f, "c0 = %.3e, c1 = %.3e, hbar2/2m = %.3f\n", c0, c1, hbar2_over_2m)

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
    rho2_q = compute_rho2(gs, basis, index, k_max)
    @printf("完了 (%.1f 秒)\n", time() - t0)

    eval_space_correlation(rho2_q, gs, basis, k_max, L_box, n_particles, filename)
    eval_spinon_charge(rho2_q, gs, basis, k_max, L_box, n_particles, qstarname, f)

    close(f)
    return vals[1]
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

"""
スピノンに付随する電荷 q* (ノート §4.1)
C(q) = ⟨F_z(q) n(-q)⟩ = Σ f_{s1} ρ₂(-q; s1, s2) + Σ_{k,k+q∈cutoff} m ⟨n_{k,m}⟩
q*(q) = C(q) / ⟨F_z(0)⟩   (q ≠ 0)
"""
function eval_spinon_charge(rho2_q, gs::Vector{Float64}, basis, k_max, L_box,
                            n_particles, filename, logio)
    n_modes = 2k_max + 1
    cell(m, s) = (s - 1) * n_modes + m
    fz = (-1.0, 0.0, 1.0)
    qidx(q) = q + 2k_max + 1

    # 一体占有 <n_{k,m}> と <Fz>, <Fz²>
    nk = zeros(n_modes, 3)
    Fz2 = 0.0
    for (i, o) in enumerate(basis)
        w = abs2(gs[i]); w < 1e-30 && continue
        mz = 0
        for s in 1:3, m in 1:n_modes
            n = Int(o[cell(m, s)])
            nk[m, s] += w * n
            mz += (s - 2) * n
        end
        Fz2 += w * mz^2
    end
    Fz0 = sum(fz[s] * nk[m, s] for m in 1:n_modes, s in 1:3)

    # ||F+ ψ||²  (S = M なら 0)
    Fp = Dict{Vector{UInt128}, Float64}()
    for (i, o) in enumerate(basis)
        c = gs[i]; abs(c) < 1e-14 && continue
        for s in 1:2, m in 1:n_modes          # m_spin: -1→0, 0→+1, 係数 √2
            ia = cell(m, s); o[ia] == 0 && continue
            new = copy(o)
            amp = sqrt(Float64(new[ia])); new[ia] -= 1
            ib = cell(m, s + 1); new[ib] += 1; amp *= sqrt(Float64(new[ib]))
            Fp[new] = get(Fp, new, 0.0) + sqrt(2.0) * amp * c
        end
    end
    FpNorm = sum(abs2, values(Fp); init = 0.0)
    F2 = Fz2 + Fz0 + FpNorm

    @printf("\n<Fz> = %.10f,  <F²> = %.10f  (S=1 なら 2),  ||F₊ψ||² = %.3e\n",
            Fz0, F2, FpNorm)
    @printf(logio, "\n<Fz> = %.10f, <F^2> = %.10f, ||F+psi||^2 = %.3e\n", Fz0, F2, FpNorm)

    # C(q) の各成分
    function C_of(q)
        qi = qidx(-q)
        C_pair = sum(fz[s1] * real(rho2_q[qi, s1, s2]) for s1 in 1:3, s2 in 1:3)
        C_self = sum(fz[s] * nk[m, s] for s in 1:3, m in 1:n_modes if 1 <= m + q <= n_modes)
        C_imag = sum(fz[s1] * imag(rho2_q[qi, s1, s2]) for s1 in 1:3, s2 in 1:3)
        return C_pair, C_self, C_imag
    end

    Cp0, Cs0, _ = C_of(0)
    @printf("C(0) = %.10f  (理論 N<Mz> = %.10f)\n", Cp0 + Cs0, n_particles * Fz0)

    qstar = Dict{Int, Float64}()
    open(filename, "w") do io
        @printf(io, "# <Fz> = %.10f, <F^2> = %.10f, ||F+psi||^2 = %.3e\n", Fz0, F2, FpNorm)
        @printf(io, "# C(0) = %.10f (theory N<Mz> = %.10f)\n", Cp0 + Cs0, n_particles * Fz0)
        @printf(io, "j, q, C_pair, C_self, C_total, Im, q*\n")
        for j in -2k_max:2k_max
            j == 0 && continue
            Cp, Cs, Ci = C_of(j)
            qs = (Cp + Cs) / Fz0
            qstar[j] = qs
            @printf(io, "%3d, %.6f, %.10f, %.10f, %.10f, %.2e, %.10f\n",
                    j, 2π * j / L_box, Cp, Cs, Cp + Cs, Ci, qs)
        end
    end

    @printf("\n  j    q*(+j)        q*(-j)\n")
    for j in 1:k_max
        @printf("%3d  %.8f  %.8f\n", j, qstar[j], qstar[-j])
    end
    # q* が q² で振る舞うと仮定した粗い外挿 (j = 1, 2)
    q_ext = (4 * qstar[1] - qstar[2]) / 3
    @printf("q*(q→0) 粗い外挿 [(4q*₁ - q*₂)/3] = %.8f\n", q_ext)
    @printf(logio, "q*(j=1) = %.10f, q*(j=2) = %.10f, extrap = %.10f\n",
            qstar[1], qstar[2], q_ext)
    return qstar
end

"""前回の実空間相関 (C_ss', Cd, CFzFz, CnFz, g2)。出力は L·G(x)。"""
function eval_space_correlation(rho2_q, gs::Vector{Float64}, basis, k_max, L_box,
                                n_particles, filename)
    q_range = -2k_max : 2k_max
    nq = length(q_range)
    q0 = 2k_max + 1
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
    toX(v) = real.(W * v) ./ L_box

    C11 = toX(rho2_q[:, 1, 1]); C22 = toX(rho2_q[:, 2, 2]); C33 = toX(rho2_q[:, 3, 3])
    C12 = toX(rho2_q[:, 1, 2]); C23 = toX(rho2_q[:, 2, 3]); C31 = toX(rho2_q[:, 3, 1])
    Cnn = toX(rho2_nn); CFF = toX(rho2_FF); CnF = toX(rho2_nF)
    g2  = Cnn .* (L_box / n_particles^2)

    open(filename, "w") do io
        @printf(io, "x, C11, C22, C33, C12, C23, C31, Cd, CFzFz, CnFz, g2_nn\n")
        for ix in eachindex(x_grid)
            @printf(io, "%6.3f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f, %.9f\n",
                    x_grid[ix], C11[ix], C22[ix], C33[ix], C12[ix], C23[ix], C31[ix],
                    Cnn[ix], CFF[ix], CnF[ix], g2[ix])
        end
    end
    return nothing
end

main()