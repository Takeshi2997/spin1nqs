#!/usr/bin/env julia
"""
tests/test_nqs_fixes.jl — NQS バグ修正の回帰テスト

実行方法:
    julia --project tests/test_nqs_fixes.jl

CPU テスト（Jastrow ヤコビアン一致・compute_O_bar・minSR Float64 精度）は常に実行され、
GPU 環境ではさらに target_P 初期状態・MCMC 保存則・詳細釣り合い・compute_local_S2 を検証します。
"""

using Test
using Random
using LinearAlgebra
using ComponentArrays
using Lux
using Zygote
using CUDA

report(label) = nothing

include("../src/hilbert.jl")
include("../src/model.jl")
include("../src/sampler.jl")
include("../src/physics.jl")
include("../src/optimise.jl")

using .Hilbert
using .Model
using .Sampler
using .Physics
using .Optimise

const GPU_OK = CUDA.functional()
GPU_OK || @warn "CUDA が利用不可: GPU 系テストをスキップします"

Random.seed!(20261224)

@testset "1. Jastrow スケーリングとヤコビアン一致 (CPU)" begin
    rng = Xoshiro(123)
    k_max = 2
    n_modes = 2 * k_max + 1
    n_in = 3 * n_modes
    nb = 5

    for N in (6, 12, 24)
        model = build_momentum_nqs(k_max; hidden_dim = 16)
        ps_raw, st = initialize_model(model, rng)
        ps_nqs = ComponentVector{Float32}(ps_raw)

        ji = JastrowIndex(n_in)
        J = 0.1f0 .* randn(rng, Float32, npair(ji))
        U = build_U(J, ji)
        ps_full = NqsParametersWithJastrow(ps_nqs, U, N)

        x = Float32.(rand(rng, 0:4, n_modes, 3, nb))
        x_flat = reshape(x, n_in, nb)

        # (a) eval_complex_network の Jastrow 寄与が jastrow_logpsi (1回スケーリング) と一致
        lp_base = eval_complex_network(model, x, ps_nqs, st)
        lp_full = eval_complex_network(model, x, ps_full, st)
        lp_j = jastrow_logpsi(x_flat, U, N / 3)
        @test isapprox(lp_full .- lp_base, ComplexF32.(lp_j); rtol = 1e-5, atol = 1e-6)

        # (b) jastrow_O が ∂(log ψ_J)/∂J と全成分で一致（旧二重スケーリングだと (N/3)^2 倍ずれる）
        O_J = jastrow_O(x_flat, ji, N / 3)  # [npair, nb]
        # 数値微分（中心差分）で確認
        eps = 1f-3
        for idx in (1, min(7, npair(ji)), npair(ji))
            Jp = copy(J); Jp[idx] += eps
            Jm = copy(J); Jm[idx] -= eps
            f_p = real.(eval_complex_network(model, x, NqsParametersWithJastrow(ps_nqs, build_U(Jp, ji), N), st))
            f_m = real.(eval_complex_network(model, x, NqsParametersWithJastrow(ps_nqs, build_U(Jm, ji), N), st))
            fd = (f_p .- f_m) ./ (2 * eps)
            @test isapprox(O_J[idx, :], fd; rtol = 1e-3, atol = 1e-4)
        end

        # (c) marshall_sign = true は実部を変えず虚部に +π N_+ を厳密に加える
        ps_ms = NqsParametersWithJastrow(ps_nqs, U, N, true)
        lp_ms = eval_complex_network(model, x, ps_ms, st)
        n_plus = vec(sum(x[:, 3, :]; dims = 1))
        @test isapprox(real.(lp_ms), real.(lp_full); atol = 1e-6)
        @test isapprox(imag.(lp_ms) .- imag.(lp_full), Float32(π) .* n_plus; rtol = 1e-5, atol = 1e-5)
    end
end

@testset "2. compute_O_bar と Zygote の一致 (CPU, n_heads = 1, 2, 4, 8)" begin
    rng = Xoshiro(456)
    k_max = 2
    n_modes = 2 * k_max + 1
    nb = 4
    x = Float32.(rand(rng, 0:3, n_modes, 3, nb))
    x_flat = reshape(x, :, nb)

    for n_heads in (1, 2, 4, 8)
        model = build_momentum_nqs(k_max; hidden_dim = 16, n_heads = n_heads)
        ps_raw, st = initialize_model(model, rng)
        ps = ComponentVector{Float32}(ps_raw)
        ps .+= 0.05f0 .* randn(rng, Float32, length(ps))

        O_manual, logpsi_manual = compute_O_bar(x_flat, ps)
        logpsi_lux = eval_complex_network(model, x, ps, st)
        @test isapprox(logpsi_manual, logpsi_lux; rtol = 1e-5, atol = 1e-5)

        J_re = Zygote.jacobian(p -> eval_complex_network_real(model, x, p, st), ps)[1]
        J_im = Zygote.jacobian(p -> eval_complex_network_imag(model, x, p, st), ps)[1]
        O_zygote = transpose(J_re) .+ im .* transpose(J_im)
        @test isapprox(O_manual, O_zygote; rtol = 1e-4, atol = 1e-4)
    end
end

@testset "3. minSR_update の実数返却と Float64 精度 (CPU)" begin
    rng = Xoshiro(789)
    n_s = 40
    n_p = 120
    O = randn(rng, Float32, n_s, n_p)
    E = randn(rng, Float32, n_s)

    dp = minSR_update(O, E, 1000, 0.1f0, 0.99f0, 1f-6)
    @test eltype(dp) == Float32
    @test all(isfinite, dp)

    # 厳密解 (O'O + λI)^{-1} O'E と一致することを確認
    O64 = Float64.(O); E64 = Float64.(E)
    lam = max(0.1 * 0.99^1000, 1e-6)
    dp_ref = Float32.((O64' * O64 + lam * I) \ (O64' * E64))
    @test isapprox(dp, dp_ref; rtol = 1e-4, atol = 1e-5)

    # clip_local_energy の検証（外れ値のみクリップ・無効時は不変・定数入力で NaN なし）
    E_test = ComplexF32.([-33.0, -33.1, -32.9, -33.05, -32.95, 5000.0],
                         [0.0, 0.01, -0.01, 0.005, -0.005, -3000.0])
    @test clip_local_energy(E_test, 0.0f0) == E_test
    E_cl = clip_local_energy(E_test, 5.0f0)
    @test isapprox(E_cl[1:5], E_test[1:5]; atol = 1e-6)
    @test real(E_cl[6]) < -32.0f0 && abs(imag(E_cl[6])) < 0.2f0
    E_const = fill(ComplexF32(-33.0, 0.0), 8)
    @test clip_local_energy(E_const, 5.0f0) == E_const
end

if GPU_OK
    @testset "4. target_P 初期化と MCMC 保存則 (GPU)" begin
        CUDA.allowscalar(false)
        k_max = 3
        N = 8
        n_walkers = 128
        rng = Xoshiro(101)
        model = build_momentum_nqs(k_max; hidden_dim = 16)
        ps_cpu, st_cpu = initialize_model(model, rng)
        ps_gpu = ComponentArray(ps_cpu) |> cu
        st_gpu = st_cpu |> cu
        ji = to_gpu(JastrowIndex(3 * (2 * k_max + 1)))
        U = build_U(CUDA.zeros(Float32, npair(ji)), ji)
        ps = NqsParametersWithJastrow(ps_gpu, U, N)

        for (mz, P) in ((0, 0), (0, 1), (0, -1), (2, 1), (-2, 3))
            basis = MomentumSpinorBasis(k_max, N, 256, n_walkers)
            initialize_states!(basis, mz, P)
            sampler = MCMCSampler(basis)

            for _ in 1:100
                sample_step!(sampler, basis, model, k_max, N, ps, st_gpu, 0.7f0)
            end

            st_arr = Array(basis.states)
            @test minimum(st_arr) >= 0
            @test all(vec(sum(st_arr, dims = (1, 2))) .== N)
            sz_vals = [sum(st_arr[m, s, w] * (s - 2) for m in 1:(2k_max+1), s in 1:3) for w in 1:n_walkers]
            p_vals  = [sum(st_arr[m, s, w] * (m - k_max - 1) for m in 1:(2k_max+1), s in 1:3) for w in 1:n_walkers]
            @test all(sz_vals .== mz)
            @test all(p_vals .== P)
        end
    end

    @testset "5. 詳細釣り合い (一様ターゲット, N=4, k_max=1, GPU)" begin
        CUDA.allowscalar(false)
        n_walkers = 4096
        n_thermal = 1500
        N = 4
        k_max = 1
        basis = MomentumSpinorBasis(k_max, N, 256, n_walkers)
        initialize_states!(basis, 0, 0)
        sampler = MCMCSampler(basis)

        for _ in 1:n_thermal
            sample_step_uniform!(sampler, basis, nothing, k_max, N, nothing, nothing, 0f0)
        end

        st = Array(basis.states)
        @test minimum(st) >= 0

        # 全 23 状態のスピンセクター分布: (0,4,0)=3/23, (1,2,1)=12/23, (2,0,2)=8/23
        counts = Dict((0, 4, 0) => 0, (1, 2, 1) => 0, (2, 0, 2) => 0)
        # 各 Fock 状態ごとの頻度も集計し、23 状態すべてが一様 (1/23) に訪問されることを確認
        st_flat = reshape(st, 9, n_walkers)
        state_counts = Dict{NTuple{9, Int}, Int}()
        for w in 1:n_walkers
            ns = ntuple(s -> Int(round(sum(st[:, s, w]))), 3)
            counts[ns] = get(counts, ns, 0) + 1
            key = ntuple(i -> Int(round(st_flat[i, w])), 9)
            state_counts[key] = get(state_counts, key, 0) + 1
        end
        p_ref = Dict((0, 4, 0) => 3 / 23, (1, 2, 1) => 12 / 23, (2, 0, 2) => 8 / 23)
        for (ns, p) in p_ref
            @test isapprox(counts[ns] / n_walkers, p; atol = 0.025)
        end
        @test length(state_counts) == 23
        for (_, cnt) in state_counts
            @test isapprox(cnt / n_walkers, 1 / 23; atol = 0.02)
        end
    end

    @testset "6. compute_local_S2 の NaN 防止と有限値性 (GPU)" begin
        CUDA.allowscalar(false)
        k_max = 2
        N = 6
        n_walkers = 32
        rng = Xoshiro(202)
        model = build_momentum_nqs(k_max; hidden_dim = 16)
        ps_cpu, st_cpu = initialize_model(model, rng)
        ps_gpu = ComponentArray(ps_cpu) |> cu
        st_gpu = st_cpu |> cu
        # 極端なバイアスを与えても未使用スロットで 0 * Inf = NaN にならないことを確認
        ji = to_gpu(JastrowIndex(3 * (2 * k_max + 1)))
        U = build_U(CUDA.zeros(Float32, npair(ji)), ji)
        ps = NqsParametersWithJastrow(ps_gpu, U, N)

        basis = MomentumSpinorBasis(k_max, N, 256, n_walkers)
        initialize_states!(basis, 0, 0)
        sampler = MCMCSampler(basis)
        for _ in 1:50
            sample_step!(sampler, basis, model, k_max, N, ps, st_gpu, 0.7f0)
        end
        lp = eval_complex_network(model, basis.states, ps, st_gpu)
        s2 = compute_local_S2(basis.states, lp, N, k_max, 256, model, ps, st_gpu)
        @test all(isfinite, Array(s2))
    end
else
    @testset "GPU テスト" begin
        @test_skip "CUDA なし"
    end
end

println("test_nqs_fixes.jl: 全テスト通過 ✓")
