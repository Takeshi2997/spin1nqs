#!/usr/bin/env julia
"""
tests/check_ed_signs.jl — r=0.35 での (A) カーネル一致 と (B) 非Marshall符号の寄与 を数秒で診断

実行:
    julia --project tests/check_ed_signs.jl
"""

using LinearAlgebra
using SparseArrays
using KrylovKit
using Printf
using CUDA

report(label) = nothing

include("../exacts/exact_hamiltonian.jl")
include("../src/renorm.jl")
include("../src/hilbert.jl")
include("../src/model.jl")
include("../src/physics.jl")

using .Exact
using .Renorm
using .Physics

# ============================================================
# (A) c0 != 0 (r = 0.35) で physics.jl カーネルと exact_hamiltonian.jl が完全一致するか
# ============================================================
function check_kernel_vs_exact()
    N = 4; kc = 3; n_modes = 2kc + 1; L = 2π; h = 1.0
    cc = couplings_from_u0_ratio(8.0, 0.35)
    rn = renormalize(cc.c0, cc.c1, L, h, kc)
    @printf("=== (A) カーネル一致検証 (N=%d, kmax=%d, r=0.35: c0b=%.6f, c1b=%.6f) ===\n",
            N, kc, rn.c0b, rn.c1b)

    basis = Exact.enumerate_basis(N, n_modes, kc, 0, 0, true)
    dim = length(basis)
    index = Dict(occ => i for (i, occ) in enumerate(basis))
    p_ed = Exact.SystemParams(kc, n_modes, Float32(L), Float32(h), Float32(rn.c0b), Float32(rn.c1b))
    H_ed = Exact.build_hamiltonian(basis, index, p_ed)

    if !CUDA.functional()
        println("  CUDA なしのためカーネル比較をスキップ")
        return
    end

    # physics.jl の _scattering_kernel! + _compute_kinetic から疎行列を構築
    states_cpu = zeros(Float32, n_modes, 3, dim)
    for (w, occ) in enumerate(basis)
        for s in 1:3, m in 1:n_modes
            states_cpu[m, s, w] = Float32(occ[(s - 1) * n_modes + m])
        end
    end
    states_gpu = CuArray(states_cpu)
    max_t = min(N, 3 * n_modes)^2 * 3 * (4 * kc + 1)
    prop_gpu = CUDA.zeros(Float32, n_modes, 3, max_t, dim)
    prop_gpu .= reshape(states_gpu, n_modes, 3, 1, :)
    me_gpu = CUDA.zeros(Float32, max_t, dim)
    cnt_gpu = CUDA.zeros(Int32, dim)
    blocks = cld(dim, 256)
    @cuda threads=256 blocks=blocks Physics._scattering_kernel!(
        states_gpu, prop_gpu, me_gpu, cnt_gpu, kc, Float32(L), Float32(rn.c0b), Float32(rn.c1b))

    p_nqs = Physics.SystemParams(kc, n_modes, Float32(L), Float32(h), Float32(rn.c0b), Float32(rn.c1b))
    E_kin = Array(Physics._compute_kinetic(states_gpu, p_nqs))
    c_max = Int(maximum(cnt_gpu))
    prop_cpu = Array(prop_gpu[:, :, 1:c_max, :])
    me_cpu = Array(me_gpu[1:c_max, :])
    cnt_cpu = Array(cnt_gpu)

    rows = Int[]; cols = Int[]; vals = Float64[]
    occ_buf = zeros(UInt128, n_modes * 3)
    for w in 1:dim
        push!(rows, w); push!(cols, w); push!(vals, Float64(E_kin[w]))
        for t in 1:cnt_cpu[w]
            val = Float64(me_cpu[t, w])
            val == 0.0 && continue
            for s in 1:3, m in 1:n_modes
                occ_buf[(s - 1) * n_modes + m] = UInt128(round(Int, prop_cpu[m, s, t, w]))
            end
            j = get(index, occ_buf, 0)
            @assert j != 0 "セクター外の遷移が生成されました!"
            push!(rows, j); push!(cols, w); push!(vals, val)
        end
    end
    H_ker = sparse(rows, cols, vals, dim, dim)
    diff_max = maximum(abs.(H_ker - H_ed))
    herm_max = maximum(abs.(H_ker - transpose(H_ker)))
    @printf("  dim = %d, max|H_kernel - H_exact| = %.3e, max|H_kernel - H_kernel'| = %.3e\n",
            dim, diff_max, herm_max)
end

# ============================================================
# (B) ED 基底状態の非 Marshall 符号の重みとエネルギー損失を評価
# ============================================================
function check_sign_structure()
    L = 2π; h = 1.0
    println("\n=== (B) ED 基底状態の Marshall 符号 (-1)^{N_+} 除去後の符号構造 ===")
    for (N, kc) in ((4, 6), (6, 4))
        n_modes = 2kc + 1
        basis = Exact.enumerate_basis(N, n_modes, kc, 0, 0, true)
        dim = length(basis)
        index = Dict(occ => i for (i, occ) in enumerate(basis))

        # 各基底状態の N_+ = Σ_m n_{m, s=3}
        sgn_marshall = Vector{Float64}(undef, dim)
        for (i, occ) in enumerate(basis)
            n_plus = sum(Int(occ[2 * n_modes + m]) for m in 1:n_modes)
            sgn_marshall[i] = iseven(n_plus) ? 1.0 : -1.0
        end

        for r in (0.0, 0.35, 1.0)
            cc = couplings_from_u0_ratio(8.0, r)
            rn = renormalize(cc.c0, cc.c1, L, h, kc)
            p_ed = Exact.SystemParams(kc, n_modes, Float32(L), Float32(h), Float32(rn.c0b), Float32(rn.c1b))
            H = Exact.build_hamiltonian(basis, index, p_ed)
            vals, vecs, _ = eigsolve(H, dim, 1, :SR; issymmetric = true, krylovdim = 50, tol = 1e-11)
            E0 = real(vals[1])
            gs = real.(vecs[1])
            gs ./= norm(gs)

            # Marshall 符号を除いた振幅: g_i = (-1)^{N_+} * gs_i
            g = gs .* sgn_marshall
            # 支配的な符号を正に揃える
            if sum(g[g .> 0] .^ 2) < sum(g[g .< 0] .^ 2)
                g .= -g
            end
            w_neg = sum(g[g .< 0] .^ 2)

            # もし非 Marshall 符号を潰して全て正にした場合（|g_i| * (-1)^{N_+}）のエネルギー
            psi_pos = abs.(g) .* sgn_marshall
            E_pos = real(dot(psi_pos, H * psi_pos))
            @printf("  N=%d kmax=%d r=%.2f | E0 = %10.5f | E(Marshall正固定) = %10.5f (差 = %+.5f) | 非Marshall負重み = %.4f%%\n",
                    N, kc, r, E0, E_pos, E_pos - E0, 100 * w_neg)
        end
    end
end

check_kernel_vs_exact()
check_sign_structure()
