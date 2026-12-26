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
include("../src/renorm.jl")

using .Hilbert
using .Model
using .Sampler
using .Physics
using .Renorm

"""srcdir 内から <prefix>*_epoch<epoch>.jld2 を自動検出する"""
function find_checkpoint(srcdir::AbstractString, prefix::AbstractString, epoch::Int)
    suffix = "_epoch$(epoch).jld2"
    matches = filter(f -> startswith(f, prefix) && endswith(f, suffix), readdir(srcdir))
    isempty(matches) && error("チェックポイントが見つかりません: $(srcdir)/$(prefix)*$(suffix)")
    length(matches) > 1 && error("複数のチェックポイントが一致しました: $(matches)")
    return "/" * matches[1]
end

function main()
    n_thermal_override = nothing
    if length(ARGS) >= 2
        srcdir = rstrip(ARGS[1], ['/', '\\'])
        epoch = parse(Int, ARGS[2])
        srcday = basename(srcdir)
        dirname = (length(ARGS) >= 3 && !isempty(ARGS[3])) ? ARGS[3] : "./data/" * srcday * "_estimated"
        if length(ARGS) >= 4 && !isempty(ARGS[4])
            n_thermal_override = parse(Int, ARGS[4])
        end
    else
        srcday = "n_scan_20261028"
        srcdir = "./data/.old/" * srcday
        epoch = 50000
        dirname = "./data/" * srcday * "_estimated"
    end
    filename = find_checkpoint(srcdir, "nqs_model_", epoch)
    filename_jastrow = find_checkpoint(srcdir, "jastrow_", epoch)

    if !isdir(dirname)
        mkpath(dirname)
    end
    
    # === 1. 物理・シミュレーションパラメータの設定 ===
    config_path = srcdir * "/config.toml"
    println("🔧 Loading configuration from: ", config_path)
    
    # 2. TOMLファイルのパース
    config = TOML.parsefile(config_path)

    # システム設定の読み込み（L_box / くりこみ / target_P を学習時と同一規則で解決）
    sys_config = config["system"]
    sp = resolve_system_params(sys_config)
    k_max = sp.k_max
    n_particles = sp.n_particles
    L_box_f64 = sp.L_box
    L_box = Float32(L_box_f64)
    hbar2_over_2m = Float32(sp.hbar2_over_2m)
    c0b = Float32(sp.c0b)
    c1b = Float32(sp.c1b)
    target_Mz = sp.target_Mz
    target_P = sp.target_P

    print_system_summary(stdout, sp)

    # 推定設定の読み込み（大 N でも初期配置 (0,N,0) の残留を防ぐため最低 4096 ステップ＋事前一様拡散）
    estimate_config = config["estimate"]
    chunk = estimate_config["chunk"]
    n_walkers = estimate_config["n_walkers"]
    n_steps = estimate_config["n_steps"]
    n_preheat = Int(get(estimate_config, "n_preheat", 500))
    n_thermal_cfg = Int(estimate_config["n_thermal"])
    n_thermal = n_thermal_override !== nothing ? n_thermal_override : max(n_thermal_cfg, 4096)
    n_interval = estimate_config["n_interval"]
    n_total = n_walkers * n_steps

    # 学習時設定の読み込み（estimate.beta 指定がなければチェックポイント時点の β(epoch) を継承）
    train_config = config["training"]
    beta_start = Float32(train_config["beta"])
    beta_end = Float32(get(train_config, "beta_end", -1.0))
    n_epochs_cfg = Int(get(train_config, "n_epochs", epoch))
    beta = haskey(estimate_config, "beta") ?
           Float32(estimate_config["beta"]) :
           scheduled_beta(epoch, n_epochs_cfg, beta_start, beta_end)
    q = Float32(get(train_config, "q", 0.0))

    # モデル設定の読み込み
    model_config = config["model"]
    arch = String(get(model_config, "arch", "legacy"))
    hidden_dim = model_config["hidden_dim"]
    n_heads = Int(get(model_config, "n_heads", 1))
    n_blocks = Int(get(model_config, "n_blocks", 1))
    activation = String(get(model_config, "activation", "tanh"))
    use_norm = Bool(get(model_config, "use_norm", false))
    feature_mode = String(get(model_config, "feature_mode", "log"))
    split_head = Bool(get(model_config, "split_head", false))
    gated = Bool(get(model_config, "gated", false))
    marshall_sign = Bool(get(model_config, "marshall_sign", false))

    # ハミルトニアン係数（renorm=true のときは裸の結合 c0b, c1b を渡す）
    params = SystemParams(
        k_max,
        2 * k_max + 1,
        L_box,
        hbar2_over_2m,
        c0b,  # c0 (密度相互作用)
        c1b   # c1 (スピン交換相互作用)
    )

    rng = Xoshiro(42)
    CUDA.allowscalar(false) # GPUのシリアルアクセス(低速化の原因)を禁止してデバッグ

    println("=== NQSポスト処理を起動します ===")
    println("環境: ", CUDA.functional() ? "GPU (CUDA)" : "CPU (警告: 動作が遅くなります)")

    # === 2. 各種構造体・ネットワークの初期化 ===
    # A. ヒルベルト空間の確保と初期状態の配置 (M_z, P に固定)
    basis = MomentumSpinorBasis(k_max, n_particles, 256, n_walkers)
    initialize_states!(basis, target_Mz, target_P)

    # B. 複素数出力NQSモデルの構築 (出力 2*n_heads ch)
    nqs_model = build_momentum_nqs(k_max;
        hidden_dim = hidden_dim, n_heads = n_heads,
        arch = arch, n_blocks = n_blocks, activation = activation, use_norm = use_norm,
        feature_mode = feature_mode, n_scale = n_particles, split_head = split_head, gated = gated)
    cp(srcdir * filename, dirname * filename, force=true)
    cp(srcdir * "/config.toml", dirname * "/config.toml", force=true)
    cp(srcdir * "/data.txt", dirname * "/data.txt", force=true)
    ps_cpu, st_cpu = load_nqs_model(dirname * filename)

    log_filename = dirname * "/log_epoch" * string(epoch) * ".txt"
    io = open(log_filename, "w")
    print_system_summary(io, sp)
   
    # 重み(ps)と状態(st)をGPUへ転送
    nqs_params = ComponentArray(ps_cpu) |> cu
    st = st_cpu |> cu

    ## Jastrow用のインデックス（2体のみ / 1体線形項ありを自動判別）
    cp(srcdir * filename_jastrow, dirname * filename_jastrow, force=true)
    ji = to_gpu(JastrowIndex(3 * (2 * k_max + 1)))
    J = load_jastrow(dirname * filename_jastrow) |> cu
    U, b_j = build_U_and_b(J, ji)

    ## 結合パラメータ
    ps = NqsParametersWithJastrow(nqs_params, U, b_j, n_particles, marshall_sign)

    # C. サンプラーバッファの確保（全 |q| ≤ 2k_max をカバーする上限）
    sampler = MCMCSampler(basis)
    max_transitions = min(n_particles, 3 * (2 * k_max + 1))^2 * 3 * (4 * k_max + 1)
    buffer = PhysicsBuffer(k_max, max_transitions, chunk)
 
    # === 3. マルコフ連鎖の熱平衡化（事前一様拡散 + Thermalization） ===
    if n_preheat > 0
        println("事前一様拡散を実施中 ($(n_preheat) ステップ)...")
        for _ in 1:n_preheat
            sample_step_uniform!(sampler, basis, nothing, k_max, n_particles, nothing, nothing, 0f0)
        end
    end
    println("マルコフ連鎖を熱平衡化中 ($(n_thermal) ステップ, beta=$(beta))...")
    for step in 1:n_thermal
        sample_step!(sampler, basis, nqs_model, k_max, n_particles, ps, st, beta)
    end
    n1_th = sum(@view(basis.states[:, 1, :])) / basis.n_walkers
    n2_th = sum(@view(basis.states[:, 2, :])) / basis.n_walkers
    n3_th = sum(@view(basis.states[:, 3, :])) / basis.n_walkers
    noff_th = n_particles - sum(@view(basis.states[k_max + 1, :, :])) / basis.n_walkers
    @printf("熱平衡化が完了しました。(post-thermal raw: <n1>=%.2f, <n2>=%.2f, <n3>=%.2f, n_off=%.2f)\n",
            n1_th, n2_th, n3_th, noff_th)

    # === 4. 推定 ===
    # サンプリングとデータ収集
    # 現在の状態でのネットワーク出力を取得 [2, n_walkers]
    println("サンプリングを実施中...")
    acc_rate = 0f0
    blurred_proposed_states = q > 0f0 ? CUDA.zeros(Float32, (2 * k_max + 1), 3, max_transitions, chunk) : nothing
    all_states = CUDA.zeros(Float32, (2 * k_max + 1), 3, n_walkers * n_steps)
    all_outputs = CUDA.zeros(ComplexF32, n_walkers * n_steps)
    for step in 1:n_steps
        for _ in 1:n_interval
            # マルコフ連鎖を1ステップ進める（事前確保した sampler.accepted を再利用）
            fill!(sampler.accepted, Int32(0))
            sample_step!(sampler, basis, sampler.accepted, nqs_model, k_max, n_particles, ps, st, beta)
            acc_rate += Float32(sum(sampler.accepted)) / basis.n_walkers
        end
        
        all_states[:, :, (step-1)*n_walkers+1 : step*n_walkers] .= basis.states
    end
    @printf(io, "accept ratio = %.4f\n", acc_rate / (n_steps * n_interval))
    println("サンプリングが完了しました。")
   
    println("=== 推定を開始します ===")
    
    logw_lst = CUDA.zeros(Float32, n_total)
    for c in Iterators.partition(1:n_total, chunk)
        if q > 0f0
            all_states[:, :, c], logw = blur(
                all_states[:, :, c],
                blurred_proposed_states,
                params,
                q,
                basis.threads,
                nqs_model, ps, st;
                beta = beta
            )
            inputs_c = all_states[:, :, c]
            outputs_c = eval_complex_network(nqs_model, inputs_c, ps, st)
            all_outputs[c] .= outputs_c
            logw_lst[c] .= logw
        else
            inputs_c = all_states[:, :, c]
            outputs_c = eval_complex_network(nqs_model, inputs_c, ps, st)
            all_outputs[c] .= outputs_c
            logw_lst[c] .= beta .* real.(outputs_c)
        end
    end
    logw_lst .-= maximum(logw_lst)
    w_lst = exp.(logw_lst)
    w_sum = sum(w_lst)
    w2 = w_sum^2 / sum(w_lst.^2) / n_total
    @printf(io, "n_eff = %.6f (beta = %.3f, q = %.3f)\n", w2, beta, q)
    @printf("n_eff = %.6f (beta = %.3f, q = %.3f)\n", w2, beta, q)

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
 
    # 相関関数の評価（Float64 の L_box_f64 とチャンク計算済みの all_outputs を使用して OOM を防ぐ）
    corr = eval_space_correlation(all_states, all_outputs, w_lst, k_max, L_box_f64, basis.threads, n_total, chunk, nqs_model, ps, st, dirname, epoch)

    dE = Float64(E_real) - (n_particles / 2.0) * sp.E2_ring
    dE_per_dimer = dE / (n_particles / 2.0)
    @printf(io, "grho0, grhoL2, x_half, x_grho1, m1, m1_sq, m2, m2_sq, dE, dE_per_dimer\n")
    @printf(io, "%.8f, %.8f, %.6f, %.6f, %.8f, %.8f, %.8f, %.8f, %.8f, %.8f\n",
            corr.grho0, corr.grhoL2, corr.x_half, corr.x_grho1,
            corr.m1, corr.m1_sq, corr.m2, corr.m2_sq, dE, dE_per_dimer)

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

    # --- チェックおよび秩序変数 m_1, m_2（ED の density_summary と同一定義）
    Sq = vec(sum(rho2_q, dims = (2, 3)))          # Σ_ab ρ2(q)（正規順序）
    npairs  = real(Sq[q0])
    maximag = maximum(abs.(imag.(rho2_q)))
    m1_sq = qmax >= 1 ? max(N + real(Sq[q0 + 1]), 0.0) / N^2 : NaN
    m1    = isfinite(m1_sq) ? sqrt(m1_sq) : NaN
    m2_sq = qmax >= 2 ? max(N + real(Sq[q0 + 2]), 0.0) / N^2 : NaN
    m2    = isfinite(m2_sq) ? sqrt(m2_sq) : NaN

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
    grho0  = gρ[ix0]
    grhoL2 = gρ[end]
    x_pos = x[ix0:end]
    g_pos = gρ[ix0:end]
    ih = findfirst(<=(grho0 / 2), g_pos)
    i1 = findfirst(<=(1.0), g_pos)
    x_half  = ih === nothing ? NaN : x_pos[ih]
    x_grho1 = i1 === nothing ? NaN : x_pos[i1]

    @printf("密度相関のチェック (q の範囲 |q| ≤ %d):\n", qmax)
    @printf("  Σ_ab ρ₂(q=0) = %.6f  (N(N-1) = %d)\n", npairs, N * (N - 1))
    @printf("  max|Im ρ₂(q)| = %.3e,  max|Gρ(x)-Gρ(-x)| = %.3e\n", maximag, asym)
    @printf("  gρ(0) = %.6f, gρ(L/2) = %.6f, x_half = %.4f, x(gρ=1) = %.4f\n",
            grho0, grhoL2, x_half, x_grho1)
    @printf("  m1 = %.6f (m1^2 = %.6f), m2 = %.6f (m2^2 = %.6f)\n",
            m1, m1_sq, m2, m2_sq)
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
    return (x = x, n = n, Gρ = Gρ, gρ = gρ, Gzz = Gzz,
            grho0 = grho0, grhoL2 = grhoL2, x_half = x_half, x_grho1 = x_grho1,
            m1 = m1, m1_sq = m1_sq, m2 = m2, m2_sq = m2_sq)
end

# 実行
main()