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

function create_unique_dir(base_name::String)
    # 1. 元の名前のディレクトリが存在しない場合はそのまま作成
    if !isdir(base_name)
        mkpath(base_name)
        return base_name
    end

    # 2. すでに存在する場合は枝番（_1, _2...）を付けて空きを探す
    i = 1
    while true
        new_name = "$(base_name)_$(i)"
        if !isdir(new_name)
            mkpath(new_name)
            return new_name
        end
        i += 1
    end
end

include("model.jl")
include("optimise.jl")
include("hilbert.jl")
include("sampler.jl")
include("physics.jl")
include("renorm.jl")

using .Model
using .Optimise
using .Hilbert
using .Sampler
using .Physics
using .Renorm

function main()
    dirname = "./data/" * Dates.format(now(), "yyyymmdd")
    dirname = create_unique_dir(dirname)
    filename  = dirname * "/data.txt"

    if isfile(filename)
        rm(filename)
    end
    touch(filename)
    commit = try readchomp(`git rev-parse --short HEAD`) catch; "unknown" end
    open(filename, "a") do io
        @printf(io, "[%s] ==== 学習開始 （Git commit:%s）====\n", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), commit)
        @printf(io, "Epoch, UnixTime, Re<E>, Im<E>, VarE, Re<S2>, Im<S2>, <n1>, <n2>, <n3>, n_off, n_eff, n_clipping,\n")
    end
 
    # === 1. 物理・シミュレーションパラメータの設定 ===
    config_path = length(ARGS) > 0 ? ARGS[1] : "config_local.toml"
    println("🔧 Loading configuration from: ", config_path)
    
    # 2. TOMLファイルのパース
    config = TOML.parsefile(config_path)

    # システム設定の読み込み（L_box / くりこみ / target_P を解決）
    sys_config = config["system"]
    sp = resolve_system_params(sys_config)
    k_max = sp.k_max
    n_particles = sp.n_particles
    L_box = Float32(sp.L_box)
    hbar2_over_2m = Float32(sp.hbar2_over_2m)
    c0b = Float32(sp.c0b)
    c1b = Float32(sp.c1b)
    target_Mz = sp.target_Mz
    target_P = sp.target_P

    # 解決済みの裸結合等も記録して config.toml を保存（post.jl から同じ条件を再現可能）
    config["resolved"] = resolved_dict(sp)
    open(dirname * "/config.toml", "w") do io
        TOML.print(io, config, sorted=true)
    end
    print_system_summary(stdout, sp)

    # 学習設定の読み込み
    train_config = config["training"]
    chunk = train_config["chunk"]
    n_walkers = train_config["n_walkers"]
    n_thermal = train_config["n_thermal"]
    n_steps = train_config["n_steps"]
    n_interval = train_config["n_interval"]
    n_epochs = train_config["n_epochs"]
    learning_rate = Float32(train_config["learning_rate"])
    lr_decay = Float32(get(train_config, "lr_decay", 1.0))
    lr_min = Float32(get(train_config, "lr_min", 0.0))
    epsilon = Float32(train_config["epsilon"])
    epsilon2 = Float32(train_config["epsilon2"])
    decay = Float32(train_config["decay"])
    lambda_min = Float32(train_config["lambda_min"])
    spring_mu = Float32(get(train_config, "spring_mu", 0.0))
    0.0f0 <= spring_mu < 1.0f0 || error("spring_mu は 0 以上 1 未満を指定してください（指定値: $spring_mu）")
    clipping_threshold = Float32(train_config["clipping_threshold"])
    e_clip_mad = Float32(get(train_config, "e_clip_mad", 0.0))
    beta = Float32(train_config["beta"])
    beta_end = Float32(get(train_config, "beta_end", -1.0))
    q = Float32(get(train_config, "q", 0.0))
    n_total = n_walkers * n_steps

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
    jastrow_linear = Bool(get(model_config, "jastrow_linear", false))
    marshall_sign = Bool(get(model_config, "marshall_sign", false))

    # IO設定の読み込み
    io_config = config["io"]
    log_iter = io_config["log_iter"]
    save_iter = io_config["save_iter"]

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

    println("=== VMCサンプリングを起動します ===")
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
    ps_cpu, st_cpu = initialize_model(nqs_model, rng)
    e_start = 1
    ## ps_cpu, st_cpu = load_nqs_model("./data/n_scan_20261030/nqs_model_20354_epoch29000.jld2")
    ## ps_old, st_old = load_nqs_model("./data/n_scan_20261015/nqs_model_18818_epoch30000.jld2")
    ## ps_cpu, st_cpu = expand_params(ps_old, k_max - 1, k_max, nqs_model, rng)
    ## e_start = 3001
    nqs_length = Lux.parameterlength(ps_cpu)
    println("モデル構成: arch=$(arch), hidden_dim=$(hidden_dim), n_blocks=$(n_blocks), act=$(activation), use_norm=$(use_norm), gated=$(gated), feat=$(feature_mode), split_head=$(split_head), jlin=$(jastrow_linear), n_heads=$(n_heads), marshall=$(marshall_sign), params=$(nqs_length)")

    # 重み(ps)と状態(st)をGPUへ転送
    nqs_params = ComponentArray(ps_cpu) |> cu
    st = st_cpu |> cu

    ## Jastrow用のインデックス
    ji = to_gpu(JastrowIndex(3 * (2 * k_max + 1)))
    J = CUDA.zeros(Float32, jastrow_length(ji, jastrow_linear))
    ## J = load_jastrow("./data/n_scan_20261030/jastrow_378_epoch29000.jld2") |> cu
    ## J_old = load_jastrow("./data/n_scan_20261015/jastrow_120_epoch30000.jld2")
    ## J = expand_jastrow(J_old, k_max - 1, k_max; s_old=(n_particles - 4) / 3, s_new=n_particles / 3) |> cu
    U, b_j = build_U_and_b(J, ji)
    n_length = nqs_length + length(J)

    ## 結合パラメータ
    ps = NqsParametersWithJastrow(nqs_params, U, b_j, n_particles, marshall_sign)

    # C. サンプラーバッファの確保
    sampler = MCMCSampler(basis)
    max_transitions = min(n_particles, 3 * (2 * k_max + 1))^2 * 3 * (4 * k_max + 1)
    buffer = PhysicsBuffer(k_max, max_transitions, chunk)
    all_states = CUDA.zeros(Float32, (2 * k_max + 1), 3, n_walkers * n_steps)
    all_outputs = CUDA.zeros(ComplexF32, n_walkers * n_steps)
    logw_lst = CUDA.zeros(Float32, n_total)
    E_lst = CUDA.zeros(ComplexF32, n_total)
    O_lst = CUDA.zeros(ComplexF32, n_total, n_length)
 
    # === 3. マルコフ連鎖の熱平衡化（事前一様拡散 + Thermalization） ===
    n_preheat = 500
    for _ in 1:n_preheat
        sample_step_uniform!(sampler, basis, nothing, k_max, n_particles, nothing, nothing, 0f0)
    end
    beta_init = scheduled_beta(e_start, n_epochs, beta, beta_end)
    println("マルコフ連鎖を熱平衡化中 (preheat=$(n_preheat) + $(n_thermal) ステップ, beta=$(beta_init))...")
    for step in 1:n_thermal
        sample_step!(sampler, basis, nqs_model, k_max, n_particles, ps, st, beta_init)
    end
    n1_th = sum(@view(basis.states[:, 1, :])) / basis.n_walkers
    n2_th = sum(@view(basis.states[:, 2, :])) / basis.n_walkers
    n3_th = sum(@view(basis.states[:, 3, :])) / basis.n_walkers
    noff_th = n_particles - sum(@view(basis.states[k_max + 1, :, :])) / basis.n_walkers
    @printf("熱平衡化が完了しました。(post-thermal raw: <n1>=%.2f, <n2>=%.2f, <n3>=%.2f, n_off=%.2f)\n",
            n1_th, n2_th, n3_th, noff_th)

    ## report("Initialize")
    # === 4. メイン学習ループ ===
    n_clipping = 0
    gnorm_max = 0f0
    prev_delta_p = nothing
    for epoch in e_start:n_epochs
        beta_cur = scheduled_beta(epoch, n_epochs, beta, beta_end)
        ## println("########## Epoch Start! ##########")
        ## prof = CUDA.@profile begin
        # A. サンプリングとデータ収集
        for step in 1:n_steps
            for _ in 1:n_interval
                # マルコフ連鎖を1ステップ進める
                sample_step!(sampler, basis, nqs_model, k_max, n_particles, ps, st, beta_cur)
            end

            all_states[:, :, (step-1)*n_walkers+1 : step*n_walkers] .= basis.states
        end
        ## report("Sampling")

        # B. エネルギー期待値・粒子数期待値の算出
        fill!(logw_lst, 0f0)
        for c in Iterators.partition(1:n_total, chunk)
            ## all_states[:, :, c], logw = blur(
            ##     all_states[:, :, c], 
            ##     blurred_proposed_states, 
            ##     params, 
            ##     q, 
            ##     basis.threads, 
            ##     nqs_model, ps, st
            ## ) ## blur
            inputs_c = all_states[:, :, c]
            outputs_c = eval_complex_network(nqs_model, inputs_c, ps, st)
            all_outputs[c] .= outputs_c
            logw = beta_cur .* real.(outputs_c) ## Reweighting
            logw_lst[c] = logw
        end
        logw_lst .-= maximum(logw_lst)
        w_lst = exp.(logw_lst)
        w_sum = sum(w_lst)
        w2 = w_sum^2 / sum(w_lst.^2) / n_total

        do_log = (epoch % log_iter == 0 || epoch == e_start)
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

            ## report("Evaluate network")
            E_loc_c = compute_local_energy(inputs_c, outputs_c, buffer.proposed_states, buffer.matrix_elements, params, basis.threads, nqs_model, ps, st)
            ## report("Compute local Energy")
            ## O_c = compute_jacobian(nqs_model, inputs_c, ps, st)  # [n_params, length(c)]
            inputs_tmp = reshape(inputs_c, (2 * k_max + 1) * 3, :)
            ON_c, _ = compute_O_bar(inputs_tmp, ps.nqs_params;
                activation = activation, feature_mode = feature_mode, n_scale = n_particles)
            O_c = vcat(ON_c, ComplexF32.(jastrow_O(inputs_tmp, ji, n_particles / 3; linear = jastrow_linear)))
            ## report("Compute jacobian")
          
            w = w_lst[c]
            E_sum  += sum(w .* E_loc_c)
            E2_sum += sum(w .* abs2.(E_loc_c))
            if do_log
                S2_loc_c = compute_local_S2(inputs_c, outputs_c, n_particles, k_max, basis.threads, nqs_model, ps, st)
                S2_sum += sum(w .* S2_loc_c)
                n1_sum += sum(transpose(w) .* inputs_c[:, 1, :])
                n2_sum += sum(transpose(w) .* inputs_c[:, 2, :])
                n3_sum += sum(transpose(w) .* inputs_c[:, 3, :])
                np0_sum += sum(transpose(w) .* inputs_c[k_max + 1, :, :])
            end
            E_lst[c] .= E_loc_c
            O_lst[c, :] .= transpose(O_c)
        end
        E_mean  = sum(E_sum)  / w_sum
        E2_mean = sum(E2_sum) / w_sum

        E_real = real(ComplexF32(E_mean))
        E_imag = imag(ComplexF32(E_mean))
        E_var  = Float32(E2_mean - abs2(E_mean))

        lr_cur = max(learning_rate * lr_decay^(epoch - 1), lr_min)

        # C. 進捗の表示
        if do_log
            S2_mean = sum(S2_sum) / w_sum
            S2_real = real(ComplexF32(S2_mean))
            S2_imag = imag(ComplexF32(S2_mean))
            n1_mean = sum(n1_sum) / w_sum
            n2_mean = sum(n2_sum) / w_sum
            n3_mean = sum(n3_sum) / w_sum
            # l≠0 モードの総占有 = N - (l=0 の占有)。states[k_max+1, :, :] が l=0 の全スピン
            n_off = n_particles - sum(np0_sum) / w_sum

            @printf("[%s] Epoch %4d | <E> = %10.5f, Var = %6.5f, <S2> = %10.5f, <n1> = %6.3f, <n2> = %6.3f, <n3> = %6.3f, n_off = %6.3f, lr = %.4f, n_clip = %4d, gnorm_max = %7.2f\n", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), 
            epoch, E_real, E_var, S2_real, n1_mean, n2_mean, n3_mean, n_off, lr_cur, n_clipping, gnorm_max)
            open(filename, "a") do io
                @printf(io, "%4d, %.3f, %10.8f, %10.8f, %10.8f, %10.8f, %10.8f, %6.5f, %6.5f, %6.5f, %6.8f, %6.8f, %4d,\n", 
                epoch, time(), E_real, E_imag, E_var, S2_real, S2_imag, n1_mean, n2_mean, n3_mean, n_off, w2, n_clipping)
            end
        end
        if epoch % save_iter == 0
            save_nqs_model(dirname, epoch, ps.nqs_params, st)
            save_jastrow(dirname, epoch, J)
        end

        ## report("Compute Average")

        # D. パラメータ更新のための勾配計算と更新
        ## delta_p = compute_SR_update(nqs_model, ps, st, inputs, E_loc, epoch, epsilon, epsilon2)

        ## minSR / SPRING
        w_lst = w_lst ./ sum(w_lst)
        O_mean = vec(sum(w_lst .* O_lst; dims=1))
        sw = sqrt.(w_lst)
        O = sw .* (O_lst .- reshape(O_mean, 1, :))
        E_for_sr = clip_local_energy(E_lst, e_clip_mad)
        E_sr_mean = sum(w_lst .* E_for_sr)
        E = sw .* (E_for_sr .- ComplexF32(E_sr_mean))
        O_r = vcat(real.(O), imag.(O))
        E_r = vcat(real.(E), imag.(E))
        delta_p = minSR_update(O_r, E_r, epoch, epsilon, decay, lambda_min;
                               prev_delta = prev_delta_p, spring_mu = spring_mu)
        ## report("SR")

        gnorm = sqrt(sum(abs2, delta_p))
        if epoch % log_iter == 0
            n_clipping = 0
            gnorm_max = 0f0
        end
        gnorm_max = max(gnorm_max, Float32(gnorm))
        if gnorm > clipping_threshold
            delta_p .*= clipping_threshold / gnorm
            n_clipping += 1
        end
        if spring_mu > 0.0f0
            if prev_delta_p === nothing
                prev_delta_p = copy(delta_p)
            else
                copyto!(prev_delta_p, delta_p)
            end
        end
        delta_p_nqs = delta_p[1:nqs_length]
        delta_p_J = delta_p[nqs_length+1:end]
        ## println("gnorm = $(gnorm), n_clipping = $(n_clipping)")
        ## println("norm of delta_p_nqs = $(sqrt(sum(abs2, delta_p_nqs))), norm of delta_p_J = $(sqrt(sum(abs2, delta_p_J)))")
        nqs_params .= nqs_params .- lr_cur .* delta_p_nqs
        J .= J .- lr_cur .* delta_p_J
        U, b_j = build_U_and_b(J, ji)
        ps = NqsParametersWithJastrow(nqs_params, U, b_j, n_particles, marshall_sign)

        ## report("End")
        ## end
        ## display(prof)
    end
    
    println("=== 学習が正常に終了しました ===")
end

# 実行
main()
