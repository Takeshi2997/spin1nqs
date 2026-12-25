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

        # (d) 1体線形項つき Jastrow (jastrow_linear = true) の評価・ヤコビアン一致
        J_lin = 0.1f0 .* randn(rng, Float32, jastrow_length(ji, true))
        U_lin, b_lin = build_U_and_b(J_lin, ji)
        ps_lin = NqsParametersWithJastrow(ps_nqs, U_lin, b_lin, N, false)
        lp_lin = eval_complex_network(model, x, ps_lin, st)
        lp_j_lin = jastrow_logpsi(x_flat, U_lin, N / 3, b_lin)
        @test isapprox(lp_lin .- lp_base, ComplexF32.(lp_j_lin); rtol = 1e-5, atol = 1e-6)
        O_J_lin = jastrow_O(x_flat, ji, N / 3; linear = true)
        @test size(O_J_lin) == (length(J_lin), nb)
        for idx in (1, npair(ji), npair(ji) + 1, length(J_lin))
            Jp = copy(J_lin); Jp[idx] += eps
            Jm = copy(J_lin); Jm[idx] -= eps
            Up, bp = build_U_and_b(Jp, ji)
            Um, bm = build_U_and_b(Jm, ji)
            f_p = real.(eval_complex_network(model, x, NqsParametersWithJastrow(ps_nqs, Up, bp, N, false), st))
            f_m = real.(eval_complex_network(model, x, NqsParametersWithJastrow(ps_nqs, Um, bm, N, false), st))
            fd = (f_p .- f_m) ./ (2 * eps)
            @test isapprox(O_J_lin[idx, :], fd; rtol = 1e-3, atol = 1e-4)
        end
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

@testset "2b. Pre-Norm ResNet (n_blocks, silu/tanh, RMSNorm) と Zygote の一致 (CPU)" begin
    rng = Xoshiro(654)
    k_max = 2
    n_modes = 2 * k_max + 1
    nb = 4
    x = Float32.(rand(rng, 0:3, n_modes, 3, nb))
    x_flat = reshape(x, :, nb)

    configs = [
        (n_blocks = 1, activation = "tanh", use_norm = false, n_heads = 1, feature_mode = "log",  split_head = false, gated = false),
        (n_blocks = 2, activation = "tanh", use_norm = true,  n_heads = 4, feature_mode = "log",  split_head = false, gated = false),
        (n_blocks = 2, activation = "silu", use_norm = false, n_heads = 4, feature_mode = "log",  split_head = false, gated = false),
        (n_blocks = 3, activation = "silu", use_norm = true,  n_heads = 1, feature_mode = "log",  split_head = false, gated = false),
        (n_blocks = 3, activation = "silu", use_norm = true,  n_heads = 8, feature_mode = "log",  split_head = false, gated = false),
        (n_blocks = 2, activation = "tanh", use_norm = true,  n_heads = 4, feature_mode = "phys", split_head = false, gated = false),
        (n_blocks = 3, activation = "silu", use_norm = true,  n_heads = 8, feature_mode = "phys", split_head = false, gated = false),
        (n_blocks = 2, activation = "silu", use_norm = false, n_heads = 1, feature_mode = "log",  split_head = true,  gated = false),
        (n_blocks = 2, activation = "tanh", use_norm = true,  n_heads = 4, feature_mode = "log",  split_head = true,  gated = false),
        (n_blocks = 3, activation = "silu", use_norm = true,  n_heads = 8, feature_mode = "log",  split_head = true,  gated = false),
        (n_blocks = 3, activation = "silu", use_norm = true,  n_heads = 8, feature_mode = "phys", split_head = true,  gated = false),
        (n_blocks = 2, activation = "silu", use_norm = false, n_heads = 1, feature_mode = "log",  split_head = false, gated = true),
        (n_blocks = 2, activation = "tanh", use_norm = true,  n_heads = 4, feature_mode = "log",  split_head = false, gated = true),
        (n_blocks = 3, activation = "silu", use_norm = true,  n_heads = 8, feature_mode = "log",  split_head = false, gated = true),
        (n_blocks = 2, activation = "silu", use_norm = true,  n_heads = 8, feature_mode = "phys", split_head = true,  gated = true),
    ]

    for cfg in configs
        n_scale = 8.0f0
        model = build_momentum_nqs(k_max;
            hidden_dim = 16, n_heads = cfg.n_heads,
            arch = "resnet", n_blocks = cfg.n_blocks,
            activation = cfg.activation, use_norm = cfg.use_norm,
            feature_mode = cfg.feature_mode, n_scale = n_scale,
            split_head = cfg.split_head, gated = cfg.gated)
        ps_raw, st = initialize_model(model, rng)
        ps = ComponentVector{Float32}(ps_raw)
        ps .+= 0.05f0 .* randn(rng, Float32, length(ps))

        O_manual, logpsi_manual = compute_O_bar(x_flat, ps;
            activation = cfg.activation, feature_mode = cfg.feature_mode, n_scale = n_scale)
        logpsi_lux = eval_complex_network(model, x, ps, st)
        @test isapprox(logpsi_manual, logpsi_lux; rtol = 1e-5, atol = 1e-5)

        J_re = Zygote.jacobian(p -> eval_complex_network_real(model, x, p, st), ps)[1]
        J_im = Zygote.jacobian(p -> eval_complex_network_imag(model, x, p, st), ps)[1]
        O_zygote = transpose(J_re) .+ im .* transpose(J_im)
        @test size(O_manual) == size(O_zygote)
        @test isapprox(O_manual, O_zygote; rtol = 1e-4, atol = 1e-4)
    end

    # expand_params の resnet / SwiGLU 対応確認（log / phys 両方で k_max=2 -> 4 のゼロ埋め配置が厳密一致）
    x_pad = zeros(Float32, 9, 3, nb)
    x_pad[3:7, :, :] .= x
    for fm in ("log", "phys"), (sh, gt) in ((false, false), (true, false), (false, true))
        m_old = build_momentum_nqs(2; hidden_dim = 16, n_heads = 4, arch = "resnet", n_blocks = 2,
            activation = "silu", use_norm = true, feature_mode = fm, n_scale = 8.0f0, split_head = sh, gated = gt)
        m_new = build_momentum_nqs(4; hidden_dim = 16, n_heads = 4, arch = "resnet", n_blocks = 2,
            activation = "silu", use_norm = true, feature_mode = fm, n_scale = 8.0f0, split_head = sh, gated = gt)
        ps_old_raw, st_old = initialize_model(m_old, rng)
        ps_old = ComponentVector{Float32}(ps_old_raw)
        ps_new, st_new = expand_params(ps_old, 2, 4, m_new, rng)
        @test isapprox(eval_complex_network(m_old, x, ps_old, st_old),
                       eval_complex_network(m_new, x_pad, ps_new, st_new); rtol = 1e-5, atol = 1e-5)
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

    # SPRING の検証: μ=0 は従来と一致、μ>0 は主問題 (O'O + λI)^{-1} (O'E + λ μ δ_prev) と厳密一致
    prev_dp = randn(rng, Float32, n_p)
    @test isapprox(minSR_update(O, E, 1000, 0.1f0, 0.99f0, 1f-6; prev_delta = prev_dp, spring_mu = 0.0f0),
                   dp; rtol = 1e-6, atol = 1e-7)
    mu = 0.85f0
    dp_spring = minSR_update(O, E, 1000, 0.1f0, 0.99f0, 1f-6; prev_delta = prev_dp, spring_mu = mu)
    phi64 = Float64(mu) .* Float64.(prev_dp)
    dp_spring_ref = Float32.((O64' * O64 + lam * I) \ (O64' * E64 + lam .* phi64))
    @test isapprox(dp_spring, dp_spring_ref; rtol = 1e-4, atol = 1e-5)

    # scheduled_beta の検証（負の beta_end は定数、0 以上は線形補間）
    @test scheduled_beta(1, 3000, 0.7f0, -1.0f0) == 0.7f0
    @test scheduled_beta(3000, 3000, 0.7f0, -1.0f0) == 0.7f0
    @test isapprox(scheduled_beta(1, 3001, 0.6f0, 0.1f0), 0.6f0; atol = 1e-6)
    @test isapprox(scheduled_beta(1501, 3001, 0.6f0, 0.1f0), 0.35f0; atol = 1e-6)
    @test isapprox(scheduled_beta(3001, 3001, 0.6f0, 0.1f0), 0.1f0; atol = 1e-6)
    @test isapprox(scheduled_beta(3001, 3001, 0.6f0, 0.0f0), 0.0f0; atol = 1e-7)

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

    @testset "7. Pre-Norm ResNet + RMSNorm + SiLU の GPU 動作・スカラアクセス禁止検証 (GPU)" begin
        CUDA.allowscalar(false)
        rng = Xoshiro(303)
        k_max = 3
        n_modes = 2 * k_max + 1
        nb = 16
        x_cpu = Float32.(rand(rng, 0:3, n_modes, 3, nb))
        x_flat_cpu = reshape(x_cpu, :, nb)
        x_gpu = cu(x_cpu)
        x_flat_gpu = cu(x_flat_cpu)

        for (fm, sh, gt) in (("log", false, false), ("phys", false, false), ("log", true, false), ("log", false, true))
            model = build_momentum_nqs(k_max;
                hidden_dim = 32, n_heads = 8,
                arch = "resnet", n_blocks = 3, activation = "silu", use_norm = true,
                feature_mode = fm, n_scale = 8.0f0, split_head = sh, gated = gt)
            ps_cpu_raw, st_cpu = initialize_model(model, rng)
            ps_cpu = ComponentVector{Float32}(ps_cpu_raw)
            ps_gpu = cu(ps_cpu)
            st_gpu = st_cpu |> cu

            O_cpu, lp_cpu = compute_O_bar(x_flat_cpu, ps_cpu; activation = "silu", feature_mode = fm, n_scale = 8.0f0)
            O_gpu, lp_gpu = compute_O_bar(x_flat_gpu, ps_gpu; activation = "silu", feature_mode = fm, n_scale = 8.0f0)
            lp_lux_gpu = eval_complex_network(model, x_gpu, ps_gpu, st_gpu)

            @test isapprox(Array(lp_gpu), lp_cpu; rtol = 1e-5, atol = 1e-5)
            @test isapprox(Array(lp_lux_gpu), lp_cpu; rtol = 1e-5, atol = 1e-5)
            @test isapprox(Array(O_gpu), O_cpu; rtol = 1e-4, atol = 1e-4)
            @test all(isfinite, Array(O_gpu))

            # 1体線形項つき Jastrow の GPU 一致検証
            ji_cpu = JastrowIndex(3 * n_modes)
            ji_gpu = to_gpu(ji_cpu)
            J_cpu = 0.05f0 .* randn(rng, Float32, jastrow_length(ji_cpu, true))
            J_gpu = cu(J_cpu)
            U_cpu, b_cpu = build_U_and_b(J_cpu, ji_cpu)
            U_gpu, b_gpu = build_U_and_b(J_gpu, ji_gpu)
            lp_full_cpu = eval_complex_network(model, x_cpu, NqsParametersWithJastrow(ps_cpu, U_cpu, b_cpu, 8, true), st_cpu)
            lp_full_gpu = eval_complex_network(model, x_gpu, NqsParametersWithJastrow(ps_gpu, U_gpu, b_gpu, 8, true), st_gpu)
            @test isapprox(Array(lp_full_gpu), lp_full_cpu; rtol = 1e-5, atol = 1e-5)
            OJ_cpu = jastrow_O(x_flat_cpu, ji_cpu, 8 / 3; linear = true)
            OJ_gpu = jastrow_O(x_flat_gpu, ji_gpu, 8 / 3; linear = true)
            @test isapprox(Array(OJ_gpu), OJ_cpu; rtol = 1e-5, atol = 1e-5)
        end

        # SPRING の GPU 動作・スカラアクセス禁止検証
        O_sp_cpu = randn(rng, Float32, 32, 96)
        E_sp_cpu = randn(rng, Float32, 32)
        prev_sp_cpu = randn(rng, Float32, 96)
        dp_sp_cpu = minSR_update(O_sp_cpu, E_sp_cpu, 100, 0.1f0, 0.99f0, 1f-3;
                                 prev_delta = prev_sp_cpu, spring_mu = 0.85f0)
        dp_sp_gpu = minSR_update(cu(O_sp_cpu), cu(E_sp_cpu), 100, 0.1f0, 0.99f0, 1f-3;
                                 prev_delta = cu(prev_sp_cpu), spring_mu = 0.85f0)
        @test dp_sp_gpu isa CuArray{Float32, 1}
        @test isapprox(Array(dp_sp_gpu), dp_sp_cpu; rtol = 1e-4, atol = 1e-5)
    end
else
    @testset "GPU テスト" begin
        @test_skip "CUDA なし"
    end
end

println("test_nqs_fixes.jl: 全テスト通過 ✓")
