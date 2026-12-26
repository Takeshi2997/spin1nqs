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
using ArgParse
using Functors
using JLD2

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

function parse_commandline()
    # 設定オブジェクトを作成
    s = ArgParseSettings()

    # 受け付ける引数の定義（未指定時は config.toml の値を継承）
    @add_arg_table! s begin
        "--params"
            help = "パラメータファイル名"
            arg_type = String
            default = "config_local.toml"
        "--k_max"
            help = "カットオフモード数"
            arg_type = Int
        "--n"
            help = "粒子数"
            arg_type = Int
        "--c0"
            help = "密度相互作用係数 c0（物理値）"
            arg_type = Float64
        "--c1"
            help = "スピン交換相互作用係数 c1（物理値）"
            arg_type = Float64
        "--u0"
            help = "一重項結合の大きさ U0 = |u0| = (2-r)c1（--ratio と併用）"
            arg_type = Float64
        "--ratio"
            help = "結合比 r = c0 / c1（--u0 と併用）"
            arg_type = Float64
        "--L_box"
            help = "環周長 L（例: 6.283185307179586）"
            arg_type = Float64
        "--renorm"
            help = "2体くりこみの有効化 (true / false)"
            arg_type = String
        "--target_P"
            help = "総運動量セクター P（既定 0、回転子励起なら 1）"
            arg_type = Int
        "--marshall_sign"
            help = "反強磁性一重項の Marshall 符号 (-1)^{N_+} の有効化 (true / false)"
            arg_type = String
        "--n_heads"
            help = "複素 Log-Sum-Exp 出力のヘッド数（既定: config.toml または 1）"
            arg_type = Int
        "--hidden_dim"
            help = "隠れ層の幅 hidden_dim（既定: config.toml）"
            arg_type = Int
        "--arch"
            help = "ネットワーク構造 (legacy / resnet)"
            arg_type = String
        "--n_blocks"
            help = "resnet の残差ブロック数（1 以上）"
            arg_type = Int
        "--activation"
            help = "resnet の活性化関数 (tanh / silu)"
            arg_type = String
        "--use_norm"
            help = "resnet の RMSNorm 有効化 (true / false)"
            arg_type = String
        "--feature_mode"
            help = "入力特徴量モード (log: 3ch / phys: 8ch 物理特徴)"
            arg_type = String
        "--split_head"
            help = "最終出力の振幅・位相ブランチ分離 (true / false)"
            arg_type = String
        "--gated"
            help = "SwiGLU 型乗算ゲート残差ブロックの有効化 (true / false)"
            arg_type = String
        "--jastrow_linear"
            help = "Jastrow への 1 体線形項 b^T x の追加 (true / false)"
            arg_type = String
        "--e_clip_mad"
            help = "勾配用 E_loc の MAD クリッピング係数（0 以下で無効、例: 5.0）"
            arg_type = Float32
        "--n_epochs"
            help = "エポック数"
            arg_type = Int
        "--n_walkers"
            help = "並列ウォーカー数 n_walkers（既定: config.toml）"
            arg_type = Int
        "--n_steps"
            help = "1エポックあたりの収集ステップ数 n_steps（既定: config.toml）"
            arg_type = Int
        "--n_interval"
            help = "サンプル収集間の MCMC ステップ数 n_interval（大 N では 12〜16 推奨）"
            arg_type = Int
        "--n_thermal"
            help = "初期熱平衡化の MCMC ステップ数 n_thermal"
            arg_type = Int
        "--lr"
            help = "初期学習率 learning_rate"
            arg_type = Float32
        "--lr_decay"
            help = "学習率の毎エポック減衰率 lr_decay（既定: config.toml または 1.0）"
            arg_type = Float32
        "--lr_min"
            help = "学習率の下限 lr_min（既定: config.toml または 0.0）"
            arg_type = Float32
        "--clip"
            help = "勾配クリッピング閾値 clipping_threshold"
            arg_type = Float32
        "--epsilon"
            help = "正則化パラメータ"
            arg_type = Float32
        "--lambda_min"
            help = "正則化の下限 lambda_min"
            arg_type = Float32
        "--spring_mu"
            help = "SPRING の慣性係数 μ（0 で通常の MinSR、推奨: 0.8〜0.9）"
            arg_type = Float32
        "--beta"
            help = "重点重みパラメータ（初期値）"
            arg_type = Float32
        "--beta_end"
            help = "学習終了時の重点重みパラメータ（0 以上で線形減衰、負値で beta 固定）"
            arg_type = Float32
        "--init"
            help = "NN 初期化ファイル名 (.jld2)"
            arg_type = String
            default = ""
        "--init_jastrow"
            help = "Jastrow 初期化ファイル名 (.jld2、省略時は --init から自動検出)"
            arg_type = String
            default = ""
        "--out"
            help = "チェックポイント出力ファイル名 (.jld2)"
            arg_type = String
            default = "none"
        "--outdir"
            help = "ログ・モデル保存先ディレクトリ（未指定時は ./data/n_scan_YYYYMMDD）"
            arg_type = String
            default = ""
    end

    # 実際のコマンドライン引数(ARGS)を解析して辞書(Dict)で返す
    return parse_args(s)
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
    # === 1. 物理・シミュレーションパラメータの設定 ===
    args = parse_commandline()

    dirname = isempty(args["outdir"]) ? ("./data/" * "n_scan_" * Dates.format(now(), "yyyymmdd")) : args["outdir"]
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

    config_path = args["params"]
    println("🔧 Loading configuration from: ", config_path)
    
    # 2. TOMLファイルのパース
    config = TOML.parsefile(config_path)

    # システム設定の読み込みと CLI 上書き
    sys_config = config["system"]
    if args["k_max"] !== nothing
        sys_config["k_max"] = args["k_max"]
    end
    if args["n"] !== nothing
        sys_config["n_particles"] = args["n"]
    end
    if args["L_box"] !== nothing
        sys_config["L_box"] = args["L_box"]
    end
    if args["target_P"] !== nothing
        sys_config["target_P"] = args["target_P"]
    end
    if args["renorm"] !== nothing
        s_rn = lowercase(strip(args["renorm"]))
        if s_rn in ("true", "1", "yes")
            sys_config["renorm"] = true
        elseif s_rn in ("false", "0", "no")
            sys_config["renorm"] = false
        else
            error("--renorm は true または false を指定してください（指定値: $(args["renorm"])）")
        end
    end

    # 結合定数の CLI 上書き（--u0/--ratio が指定された場合は (c0, c1) も整合更新）
    if args["u0"] !== nothing || args["ratio"] !== nothing
        if args["u0"] !== nothing
            sys_config["u0"] = args["u0"]
        end
        if args["ratio"] !== nothing
            sys_config["ratio"] = args["ratio"]
        end
        haskey(sys_config, "u0") && haskey(sys_config, "ratio") ||
            error("--u0 と --ratio は両方指定するか、config.toml に片方を記載してください")
        cc = couplings_from_u0_ratio(sys_config["u0"], sys_config["ratio"])
        sys_config["c0"] = cc.c0
        sys_config["c1"] = cc.c1
    elseif args["c0"] !== nothing || args["c1"] !== nothing
        delete!(sys_config, "u0")
        delete!(sys_config, "ratio")
        if args["c0"] !== nothing
            sys_config["c0"] = args["c0"]
        end
        if args["c1"] !== nothing
            sys_config["c1"] = args["c1"]
        end
    end

    sp = resolve_system_params(sys_config)
    k_max = sp.k_max
    n_particles = sp.n_particles
    L_box = Float32(sp.L_box)
    hbar2_over_2m = Float32(sp.hbar2_over_2m)
    c0b = Float32(sp.c0b)
    c1b = Float32(sp.c1b)
    target_Mz = sp.target_Mz
    target_P = sp.target_P

    # 学習設定の読み込みと CLI 上書き
    train_config = config["training"]
    if args["n_epochs"] !== nothing
        train_config["n_epochs"] = args["n_epochs"]
    end
    if args["n_walkers"] !== nothing
        train_config["n_walkers"] = args["n_walkers"]
    end
    if args["n_steps"] !== nothing
        train_config["n_steps"] = args["n_steps"]
    end
    if args["n_interval"] !== nothing
        train_config["n_interval"] = args["n_interval"]
    end
    if args["n_thermal"] !== nothing
        train_config["n_thermal"] = args["n_thermal"]
    end
    if args["lr"] !== nothing
        train_config["learning_rate"] = Float64(args["lr"])
    end
    if args["lr_decay"] !== nothing
        train_config["lr_decay"] = Float64(args["lr_decay"])
    end
    if args["lr_min"] !== nothing
        train_config["lr_min"] = Float64(args["lr_min"])
    end
    if args["clip"] !== nothing
        train_config["clipping_threshold"] = Float64(args["clip"])
    end
    if args["e_clip_mad"] !== nothing
        train_config["e_clip_mad"] = Float64(args["e_clip_mad"])
    end
    if args["epsilon"] !== nothing
        train_config["epsilon"] = Float64(args["epsilon"])
    end
    if args["lambda_min"] !== nothing
        train_config["lambda_min"] = Float64(args["lambda_min"])
    end
    if args["spring_mu"] !== nothing
        train_config["spring_mu"] = Float64(args["spring_mu"])
    end
    if args["beta"] !== nothing
        train_config["beta"] = Float64(args["beta"])
    end
    if args["beta_end"] !== nothing
        train_config["beta_end"] = Float64(args["beta_end"])
    end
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
    0.0f0 <= spring_mu < 1.0f0 || error("--spring_mu は 0 以上 1 未満を指定してください（指定値: $spring_mu）")
    clipping_threshold = Float32(train_config["clipping_threshold"])
    e_clip_mad = Float32(get(train_config, "e_clip_mad", 0.0))
    beta = Float32(train_config["beta"])
    beta_end = Float32(get(train_config, "beta_end", -1.0))
    q = Float32(get(train_config, "q", 0.0))
    n_total = n_walkers * n_steps

    # モデル設定の読み込みと CLI 上書き
    model_config = config["model"]
    if args["marshall_sign"] !== nothing
        s_ms = lowercase(strip(args["marshall_sign"]))
        if s_ms in ("true", "1", "yes")
            model_config["marshall_sign"] = true
        elseif s_ms in ("false", "0", "no")
            model_config["marshall_sign"] = false
        else
            error("--marshall_sign は true または false を指定してください（指定値: $(args["marshall_sign"])）")
        end
    end
    if args["n_heads"] !== nothing
        model_config["n_heads"] = args["n_heads"]
    end
    if args["hidden_dim"] !== nothing
        model_config["hidden_dim"] = args["hidden_dim"]
    end
    if args["arch"] !== nothing
        model_config["arch"] = lowercase(strip(args["arch"]))
    end
    if args["n_blocks"] !== nothing
        model_config["n_blocks"] = args["n_blocks"]
    end
    if args["activation"] !== nothing
        model_config["activation"] = lowercase(strip(args["activation"]))
    end
    if args["use_norm"] !== nothing
        s_un = lowercase(strip(args["use_norm"]))
        if s_un in ("true", "1", "yes")
            model_config["use_norm"] = true
        elseif s_un in ("false", "0", "no")
            model_config["use_norm"] = false
        else
            error("--use_norm は true または false を指定してください（指定値: $(args["use_norm"])）")
        end
    end
    if args["feature_mode"] !== nothing
        model_config["feature_mode"] = lowercase(strip(args["feature_mode"]))
    end
    if args["split_head"] !== nothing
        s_sh = lowercase(strip(args["split_head"]))
        if s_sh in ("true", "1", "yes")
            model_config["split_head"] = true
        elseif s_sh in ("false", "0", "no")
            model_config["split_head"] = false
        else
            error("--split_head は true または false を指定してください（指定値: $(args["split_head"])）")
        end
    end
    if args["gated"] !== nothing
        s_gt = lowercase(strip(args["gated"]))
        if s_gt in ("true", "1", "yes")
            model_config["gated"] = true
        elseif s_gt in ("false", "0", "no")
            model_config["gated"] = false
        else
            error("--gated は true または false を指定してください（指定値: $(args["gated"])）")
        end
    end
    if args["jastrow_linear"] !== nothing
        s_jl = lowercase(strip(args["jastrow_linear"]))
        if s_jl in ("true", "1", "yes")
            model_config["jastrow_linear"] = true
        elseif s_jl in ("false", "0", "no")
            model_config["jastrow_linear"] = false
        else
            error("--jastrow_linear は true または false を指定してください（指定値: $(args["jastrow_linear"])）")
        end
    end
    # --arch 未指定でも resnet 専用オプションが指定されていれば自動で resnet に切替
    if args["arch"] === nothing &&
       (args["n_blocks"] !== nothing || args["activation"] !== nothing || args["use_norm"] !== nothing ||
        lowercase(strip(String(get(model_config, "feature_mode", "log")))) != "log" ||
        Bool(get(model_config, "split_head", false)) ||
        Bool(get(model_config, "gated", false))) &&
       lowercase(strip(String(get(model_config, "arch", "legacy")))) == "legacy"
        model_config["arch"] = "resnet"
    end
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

    config["resolved"] = resolved_dict(sp)
    open(dirname * "/config.toml", "w") do io
        TOML.print(io, config, sorted=true)
    end
    print_system_summary(stdout, sp)
 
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
    ji = to_gpu(JastrowIndex(3 * (2 * k_max + 1)))
    J = CUDA.zeros(Float32, jastrow_length(ji, jastrow_linear))
    initfilename = args["init"]
    if initfilename == "fresh" || isempty(initfilename)
        ps_cpu, st_cpu = initialize_model(nqs_model, rng)
    else
        isfile(initfilename) || error("--init で指定されたファイルが見つかりません: $initfilename")
        # 対応する Jastrow チェックポイントを解決（--init_jastrow 指定優先、未指定時は自動検出）
        j_initfilename = args["init_jastrow"]
        if isempty(j_initfilename)
            j_initfilename = splitext(initfilename)[1] * "_jastrow.jld2"
            if !isfile(j_initfilename)
                m_ep = match(r"_epoch(\d+)\.jld2$", basename(initfilename))
                if m_ep !== nothing
                    init_dir = Base.dirname(initfilename)
                    init_dir = isempty(init_dir) ? "." : init_dir
                    suffix = "_epoch$(m_ep.captures[1]).jld2"
                    j_matches = filter(f -> startswith(f, "jastrow_") && endswith(f, suffix), readdir(init_dir))
                    if length(j_matches) == 1
                        j_initfilename = joinpath(init_dir, j_matches[1])
                    end
                end
            end
        end
        isfile(j_initfilename) || error("対応する Jastrow ファイルが見つかりません: $j_initfilename")
        ps_cpu, st_cpu = load_nqs_model(initfilename)
        J = load_jastrow(j_initfilename) |> cu
    end
    e_start = 1
    nqs_length = Lux.parameterlength(ps_cpu)
    # 読み込んだ Jastrow の長さに合わせて jastrow_linear を整合（旧 2 体のみのチェックポイント読み込みにも対応）
    if length(J) == npair(ji) && jastrow_linear
        J = vcat(J, CUDA.zeros(Float32, ji.n))
    elseif length(J) == npair(ji) + ji.n && !jastrow_linear
        jastrow_linear = true
    end
    beta_desc = beta_end >= 0.0f0 ? "$(beta)->$(beta_end)" : "$(beta)"
    println("モデル構成: arch=$(arch), hidden_dim=$(hidden_dim), n_blocks=$(n_blocks), act=$(activation), use_norm=$(use_norm), gated=$(gated), feat=$(feature_mode), split_head=$(split_head), jlin=$(jastrow_linear), n_heads=$(n_heads), marshall=$(marshall_sign), params=$(nqs_length)+$(length(J))")
    println("学習設定  : n_walkers=$(n_walkers), n_steps=$(n_steps), n_interval=$(n_interval), n_thermal=$(n_thermal), spring_mu=$(spring_mu), beta=$(beta_desc)")
    U, b_j = build_U_and_b(J, ji)

    n_length = nqs_length + length(J)
 
    # 重み(ps)と状態(st)をGPUへ転送
    nqs_params = ComponentArray(ps_cpu) |> cu
    st = st_cpu |> cu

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
    # 全ウォーカーが (0, N, 0), k=0 に集中した状態から始めると、特に --init ウォームスタートや大 N で
    # ボーズ増強ピークに長時間取り残されるため、先に一様提案でヒルベルト空間全体に拡散させてから熱平衡化する。
    n_preheat = 500
    for _ in 1:n_preheat
        sample_step_uniform!(sampler, basis, nothing, k_max, n_particles, nothing, nothing, 0f0)
    end
    is_warm_start = !(initfilename == "fresh" || isempty(initfilename))
    n_thermal_eff = is_warm_start ? max(n_thermal, 2048) : n_thermal
    beta_init = scheduled_beta(e_start, n_epochs, beta, beta_end)
    println("マルコフ連鎖を熱平衡化中 (preheat=$(n_preheat) + $(n_thermal_eff) ステップ, beta=$(beta_init))...")
    for step in 1:n_thermal_eff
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
            logw = beta_cur .* real.(outputs_c) # Reweighting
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

            @printf("[%s] Epoch %4d | <E> = %10.5f, Var = %6.5f, <S2> = %10.5f, <n1> = %6.3f, <n2> = %6.3f, <n3> = %6.3f, n_off = %6.3f, n_eff = %5.3f, lr = %.4f, n_clip = %4d, gnorm_max = %7.2f\n", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), 
            epoch, E_real, E_var, S2_real, n1_mean, n2_mean, n3_mean, n_off, w2, lr_cur, n_clipping, gnorm_max)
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
    
    ps_cpu = fmap(Array, ps.nqs_params)
    st_cpu = fmap(Array, st)
    J_cpu = fmap(Array, J)
    filename = args["out"]
    if filename !== "none"
        @save filename ps_cpu st_cpu
        @save splitext(filename)[1] * "_jastrow.jld2" J_cpu
    end

    println("=== 学習が正常に終了しました ===")
end

# 実行
main()
