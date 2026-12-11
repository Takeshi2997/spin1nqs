using TOML
using LinearAlgebra
using CUDA
using Random
using Lux
using Optimisers
using Zygote
using ComponentArrays
using Printf
using Dates
using Statistics

const start_ref = Ref{UInt64}(time_ns())
function reset_start!()
    start_ref[] = time_ns()
end
function get_elapsed()
    return (time_ns() - start_ref[]) / 1e6
end
reset_start!()

function report(label)
    CUDA.synchronize()   # 非同期実行の完了を待つ (重要)
    time = get_elapsed()
    @printf("%-30s, Elapsed time %5.3f ms\n", label, time)
    reset_start!()
end

include("../src/hilbert.jl")
## include("../tests/ed_from_kernel.jl")
include("../src/model.jl")
include("../src/sampler.jl")
include("../src/physics.jl")

using .Hilbert
using .Model
using .Sampler
using .Physics

function main()
    srcday = "n_scan_20261028"
    srcdir = "./data/.old/" * srcday
    epoch = 50000
    filename = "/nqs_model_18818_epoch" * string(epoch) * ".jld2"
    filename_jastrow = "/jastrow_120_epoch" * string(epoch) * ".jld2"

    dirname = "./data/" * srcday * "_estimated"
    if !isdir(dirname)
        mkpath(dirname)
    end
    
    # === 1. 物理・シミュレーションパラメータの設定 ===
    config_path = srcdir * "/config.toml"
    println("🔧 Loading configuration from: ", config_path)
    
    # 2. TOMLファイルのパース
    config = TOML.parsefile(config_path)

    # システム設定の読み込み
    sys_config = config["system"]
    k_max = sys_config["k_max"]
    n_particles = sys_config["n_particles"]
    L_box = n_particles * 2 * π / 4
    hbar2_over_2m = Float32(sys_config["hbar2_over_2m"])
    c0 = Float32(sys_config["c0"])
    c1 = Float32(sys_config["c1"])
    target_Mz = sys_config["target_Mz"]

    # 推定設定の読み込み
    estimate_config = config["estimate"]
    chunk = estimate_config["chunk"]
    n_walkers = estimate_config["n_walkers"]
    n_steps = estimate_config["n_steps"]
    n_thermal = estimate_config["n_thermal"]
    n_interval = estimate_config["n_interval"]
    n_total = n_walkers * n_steps

    # 学習時設定の読み込み
    train_config = config["training"]
    beta = Float32(train_config["beta"])
    q = Float32(train_config["q"])

    # モデル設定の読み込み
    model_config = config["model"]
    hidden_dim = model_config["hidden_dim"]

    # ハミルトニアン係数（接触相互作用）
    params = SystemParams(
        k_max,
        2 * k_max + 1,
        L_box,
        hbar2_over_2m,
        c0,  # c0 (密度相互作用)
        c1   # c1 (スピン交換相互作用)
    )

    rng = Xoshiro(42)
    CUDA.allowscalar(false) # GPUのシリアルアクセス(低速化の原因)を禁止してデバッグ

    println("=== NQSポスト処理を起動します ===")
    println("環境: ", CUDA.functional() ? "GPU (CUDA)" : "CPU (警告: 動作が遅くなります)")

    # === 2. 各種構造体・ネットワークの初期化 ===
    # A. ヒルベルト空間の確保と初期状態の配置 (M_z=0に固定)
    basis = MomentumSpinorBasis(k_max, n_particles, 256, n_walkers)
    initialize_states!(basis, target_Mz)

    # B. 複素数出力NQSモデルの構築 (出力2ch)
    nqs_model = build_momentum_nqs(k_max, hidden_dim=hidden_dim)
    cp(srcdir * filename, dirname * filename, force=true)
    cp(srcdir * "/config.toml", dirname * "/config.toml", force=true)
    cp(srcdir * "/data.txt", dirname * "/data.txt", force=true)
    ps_cpu, st_cpu = load_nqs_model(dirname * filename)

    filename  = dirname * "/log_epoch" * string(epoch) * ".txt"
    io = open(filename, "w")
   
    # 重み(ps)と状態(st)をGPUへ転送
    nqs_params = ComponentArray(ps_cpu) |> cu
    st = st_cpu |> cu

    ## Jastrow用のインデックス
    cp(srcdir * filename_jastrow, dirname * filename_jastrow, force=true)
    ji = to_gpu(JastrowIndex(3 * (2 * k_max + 1)))
    J = CUDA.zeros(Float32, npair(ji))
    J = load_jastrow(dirname * filename_jastrow) |> cu
    U = build_U(J, ji)

    ## 結合パラメータ
    ps = NqsParametersWithJastrow(nqs_params, U, n_particles)

    # C. サンプラーバッファの確保
    sampler = MCMCSampler(basis)
    buffer = PhysicsBuffer(k_max, min(n_particles, 3 * (2 * k_max + 1))^2 * 3 * (2 * k_max + 1), chunk)
 
    # === 3. マルコフ連鎖の熱平衡化（Thermalization） ===
    println("マルコフ連鎖を熱平衡化中 ($(n_thermal) ステップ)...")
    for step in 1:n_thermal
        sample_step!(sampler, basis, nqs_model, k_max, n_particles, ps, st, beta)
    end
    println("熱平衡化が完了しました。")

    # === 4. 推定 ===
    # サンプリングとデータ収集
    # 現在の状態でのネットワーク出力を取得 [2, n_walkers]
    println("サンプリングを実施中...")
    acc_rate = 0f0
    max_transitions = min(n_particles, 3 * (2 * k_max + 1))^2 * 3 * (4 * k_max + 1)
    blurred_proposed_states = CUDA.zeros(Float32, (2 * k_max + 1), 3, max_transitions, chunk)
    all_states = CUDA.zeros(Float32, (2 * k_max + 1), 3, n_walkers * n_steps)
    all_outputs = CUDA.zeros(ComplexF32, n_walkers * n_steps)
    for step in 1:n_steps
        for _ in 1:n_interval
            # マルコフ連鎖を1ステップ進める
            n_accepted = CUDA.zeros(Float32, basis.n_walkers)
            sample_step!(sampler, basis, n_accepted, nqs_model, k_max, n_particles, ps, st, beta)
            acc_rate += sum(n_accepted) / basis.n_walkers
        end
        
        all_states[:, :, (step-1)*n_walkers+1 : step*n_walkers] .= basis.states
    end
    @printf(io, "accept ratio = %.4f\n", acc_rate / (n_steps * n_interval))
    println("サンプリングが完了しました。")
   
    println("=== 推定を開始します ===")
    
    logw_lst = CUDA.zeros(Float32, n_total)
    for c in Iterators.partition(1:n_total, chunk)
        all_states[:, :, c], logw = blur(
            all_states[:, :, c], 
            blurred_proposed_states, 
            params, 
            q, 
            basis.threads, 
            nqs_model, ps, st
        ) ## Blur
        inputs_c = all_states[:, :, c]
        outputs_c = eval_complex_network(nqs_model, inputs_c, ps, st)
        all_outputs[c] .= outputs_c
        ## logw = beta .* real.(outputs_c) ## Reweighting
        logw_lst[c] = logw
    end
    logw_lst .-= maximum(logw_lst)
    w_lst = exp.(logw_lst)
    w_sum = sum(w_lst)
    w2 = w_sum^2 / sum(w_lst.^2) / n_total

    E_sum  = 0
    E2_sum = 0
    S2_sum = 0
    n1_sum = 0
    n2_sum = 0
    n3_sum = 0
    np0_sum = 0
    for c in Iterators.partition(1:n_total, chunk)
        inputs_c = all_states[:, :, c]
        outputs_c = all_outputs[c]

        E_loc_c = compute_local_energy(inputs_c, outputs_c, buffer.proposed_states, buffer.matrix_elements, params, basis.threads, nqs_model, ps, st)
        S2_loc_c = compute_local_S2(inputs_c, outputs_c, n_particles, k_max, basis.threads, nqs_model, ps, st)
      
        w = w_lst[c]
        E_sum  += sum(w .* E_loc_c)
        E2_sum += sum(w .* abs2.(E_loc_c))
        S2_sum += sum(w .* S2_loc_c)
        n1_sum += sum(transpose(w) .* inputs_c[:, 1, :])
        n2_sum += sum(transpose(w) .* inputs_c[:, 2, :])
        n3_sum += sum(transpose(w) .* inputs_c[:, 3, :])
        np0_sum += sum(transpose(w) .* inputs_c[k_max + 1, :, :])
    end
    E_mean  = sum(E_sum)  / w_sum
    E2_mean = sum(E2_sum) / w_sum
    S2_sum  = sum(S2_sum) / w_sum

    E_real = real(ComplexF32(E_mean))
    E_imag = imag(ComplexF32(E_mean))
    E_var  = Float32(E2_mean - abs2(E_mean))
    S2_real = real(ComplexF32(S2_sum))
    S2_imag = imag(ComplexF32(S2_sum))

    n1_mean = sum(n1_sum) / w_sum
    n2_mean = sum(n2_sum) / w_sum
    n3_mean = sum(n3_sum) / w_sum
    # l≠0 モードの総占有 = N - (l=0 の占有)。states[k_max+1, :, :] が l=0 の全スピン
    n_off = n_particles - sum(np0_sum) / w_sum

    @printf(io, "Re<E>, Im<E>, VarE, Re<S2>, Im<S2>, <n1>, <n2>, <n3>, n_off, \n")
    @printf(io, "%10.8f, %10.8f, %10.8f, %10.8f, %10.8f, %6.5f, %6.5f, %6.5f, %6.8f, \n", 
    E_real, E_imag, E_var, S2_real, S2_imag, n1_mean, n2_mean, n3_mean, n_off)
 
    # 相関関数の評価
    inputs = Float32.(all_states)
    outputs = eval_complex_network(nqs_model, inputs, ps, st)
    eval_space_correlation(all_states, outputs, w_lst, k_max, L_box, basis.threads, n_total, chunk, nqs_model, ps, st, dirname, epoch)

    println("=== 計算が終了しました ===")
    close(io)
end

"""
実空間の密度相関を ED (ed_main.jl の eval_density_correlation) と同じ規格化で出力する。

出力ファイル density_correlation_epoch<epoch>.txt の列:
  x, θ = x/R,
  Gρ(x)  = ⟨:ρ(x) ρ(0):⟩                （L 倍しない）
  gρ(x)  = Gρ / (N(N-1)/L²)              （無相関で 1、角度平均が 1）
  Gzz(x) = ⟨:F_z(x) F_z(0):⟩
  n_ab(x) = ⟨:ρ_a(x) ρ_b(0):⟩           （a,b = 1,2,3 ↔ m = -1,0,+1 を仮定、9 成分）

旧版の出力との関係: 旧 Cd = L·Gρ、旧 C_ab = L·n_ab。

q の範囲は rho2 配列の大きさから自動で決める（現在の compute_local_correlation は
|q| ≤ k_max。|q| ≤ 2k_max に拡張すればこの関数はそのまま使える）。
"""
function eval_space_correlation(states, outputs, w, k_max, L_box, threads, n_total, chunk,
                                nqs_model, ps, st, dirname, epoch; nx::Int = 1001)
    filename = dirname * "/density_correlation" * "_epoch" * string(epoch) * ".txt"

    w_sum = sum(w)
    N  = Int(round(sum(Array(states[:, :, 1]))))    # 粒子数（全サンプルで共通）
    R  = L_box / (2π)
    mz = (-1.0, 0.0, 1.0)

    # --- q = 0 成分（対角）: ⟨N_a (N_b - δ_ab)⟩ を直接計算
    Ns_w = Array(dropdims(sum(states, dims = 1), dims = 1))    # [3, n_samples]
    w_cpu = Array(w)
    Q0 = zeros(Float64, 3, 3)
    for a in 1:3, b in 1:3
        Q0[a, b] = sum(Ns_w[a, :] .* (Ns_w[b, :] .- (a == b ? 1 : 0)) .* w_cpu) / w_sum
    end

    # --- 運動量空間の相関（全 9 成分）
    rho2_q_loc = nothing
    for c in Iterators.partition(1:n_total, chunk)
        rho2_c = compute_local_correlation(states[:, :, c], outputs[c], k_max, threads,
                                           nqs_model, ps, st)
        part = dropdims(sum(rho2_c .* reshape(w[c], 1, 1, 1, :), dims = 4), dims = 4)
        rho2_q_loc = rho2_q_loc === nothing ? part : rho2_q_loc .+ part
    end
    rho2_q = ComplexF64.(Array(rho2_q_loc)) ./ w_sum            # [nq, 3, 3]

    nq   = size(rho2_q, 1)
    qmax = (nq - 1) ÷ 2
    q0   = qmax + 1
    rho2_q[q0, :, :] .= Q0                                       # q = 0 を対角値で置き換え

    # --- チェック
    npairs  = real(sum(rho2_q[q0, :, :]))
    maximag = maximum(abs.(imag.(rho2_q)))

    # --- 実空間へ（ED と同じ約束: ψ(x) = L^{-1/2} Σ_k a_k e^{ikx}）
    x  = collect(range(-L_box / 2, L_box / 2, length = nx))     # nx 奇数で x = 0 を含む
    k  = (2π / L_box) .* collect(-qmax:qmax)
    Wm = cis.(-(x * k'))
    toX(v) = real.(Wm * v) ./ L_box^2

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
    asym = maximum(abs.(Gρ .- reverse(Gρ)))
    ix0 = (nx + 1) ÷ 2

    @printf("密度相関のチェック (q の範囲 |q| ≤ %d):\n", qmax)
    @printf("  Σ_ab ρ₂(q=0) = %.6f  (N(N-1) = %d)\n", npairs, N * (N - 1))
    @printf("  max|Im ρ₂(q)| = %.3e,  max|Gρ(x)-Gρ(-x)| = %.3e\n", maximag, asym)
    @printf("  gρ(0) = %.6f, gρ(L/2) = %.6f\n", gρ[ix0], gρ[end])
    qmax < 2k_max && @printf("  注意: |q| ≤ %d のみ（全範囲は |q| ≤ %d）。短距離と裾に打ち切りの誤差あり\n",
                             qmax, 2k_max)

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

# 実行
main()