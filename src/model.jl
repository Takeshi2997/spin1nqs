module Model

using CUDA
using Lux
using Zygote
using JLD2
using Functors
using Random
using NNlib 
using ComponentArrays
using Combinatorics

export build_momentum_nqs, save_nqs_model, load_nqs_model, initialize_model, 
eval_complex_network, eval_complex_network_real, eval_complex_network_imag, expand_params, expand_jastrow, 
JastrowIndex, to_gpu, npair, build_U, jastrow_O, jastrow_logpsi, NqsParametersWithJastrow, 
save_jastrow, load_jastrow, RMSNormLayer, resolve_activation

const RMSNORM_EPS = 1.0f-6

"""
RMSNorm（Root Mean Square Layer Normalization）層。
各ウォーカー（列）ごとに隠れ層の二乗平均平方根で割り、学習可能スケール γ を掛ける。
BatchNorm と異なり配置間の依存を持たないため、波動関数 ψ(x) の独立性を完全に保つ。
"""
struct RMSNormLayer <: Lux.AbstractLuxLayer
    dims::Int
    eps::Float32
end
RMSNormLayer(dims::Int; eps::Float32 = RMSNORM_EPS) = RMSNormLayer(dims, eps)

Lux.initialparameters(::AbstractRNG, l::RMSNormLayer) = (scale = ones(Float32, l.dims),)
Lux.initialstates(::AbstractRNG, ::RMSNormLayer) = NamedTuple()
Lux.parameterlength(l::RMSNormLayer) = l.dims
Lux.statelength(::RMSNormLayer) = 0

function (l::RMSNormLayer)(x::AbstractVecOrMat, ps, st)
    ms = sum(x .* x; dims = 1) ./ Float32(l.dims)
    inv_rms = Float32(1) ./ sqrt.(ms .+ l.eps)
    return ps.scale .* (x .* inv_rms), st
end

"""活性化関数名 ("tanh" / "silu") を関数オブジェクトに変換する"""
function resolve_activation(name::AbstractString)
    s = lowercase(strip(name))
    if s == "tanh"
        return tanh_fast
    elseif s in ("silu", "swish")
        return swish
    else
        error("未対応の活性化関数です: $name（\"tanh\" または \"silu\" を指定してください）")
    end
end

struct NqsParametersWithJastrow
    nqs_params::ComponentVector{Float32}   # NQSのパラメータ
    U::AbstractMatrix{Float32}             # ジャストローパラメータ
    N::Int                                 # 系の粒子数
    marshall_sign::Bool                    # true のとき反強磁性一重項の基準符号 (-1)^{N_+} (+iπ N_+) を付与
end
NqsParametersWithJastrow(nqs_params, U, N) = NqsParametersWithJastrow(nqs_params, U, N, false)

"""
波数空間のスピン1ボゾン系向けNQSを構築する関数
- hidden_dim : 隠れ層の幅
- n_heads    : 出力の複素 Log-Sum-Exp チャネル数（既定 1。4〜8 で符号反転ノードを滑らかに表現）
- arch       : "legacy"（従来の1段SkipConnection、旧チェックポイント互換）
               または "resnet"（Pre-Norm 2層残差ブロック × n_blocks 段）
- n_blocks   : arch == "resnet" 時の残差ブロック数（1 以上）
- activation : "tanh" または "silu"（arch == "resnet" で有効）
- use_norm   : true で各残差ブロック入口と出力前に RMSNorm を挿入（arch == "resnet" で有効）
"""
function build_momentum_nqs(k_max::Int;
                            hidden_dim::Int = 32,
                            n_heads::Int = 1,
                            arch::AbstractString = "legacy",
                            n_blocks::Int = 1,
                            activation::AbstractString = "tanh",
                            use_norm::Bool = false)
    n_heads >= 1 || error("n_heads は 1 以上を指定してください（指定値: $n_heads）")
    n_blocks >= 1 || error("n_blocks は 1 以上を指定してください（指定値: $n_blocks）")
    n_modes = 2 * k_max + 1
    input_features = n_modes * 3 # (波数モード数) × (スピン3成分)

    arch_norm = lowercase(strip(arch))
    if arch_norm == "legacy"
        # 既存チェックポイントと完全互換の 4 層 Chain
        return Chain(
            FlattenLayer(),
            Dense(input_features => hidden_dim, tanh_fast),
            SkipConnection(Dense(hidden_dim => hidden_dim, tanh_fast), +),
            Dense(hidden_dim => 2 * n_heads)
        )
    elseif arch_norm == "resnet"
        act_fn = resolve_activation(activation)
        layers = Pair{Symbol, Any}[
            :flatten => FlattenLayer(),
            :in_proj => Dense(input_features => hidden_dim),
        ]
        for b in 1:n_blocks
            blk_sym = Symbol("block_", b)
            if use_norm
                blk = SkipConnection(
                    Chain(;
                        norm = RMSNormLayer(hidden_dim),
                        fc1  = Dense(hidden_dim => hidden_dim, act_fn),
                        fc2  = Dense(hidden_dim => hidden_dim),
                    ),
                    +
                )
            else
                blk = SkipConnection(
                    Chain(;
                        fc1 = Dense(hidden_dim => hidden_dim, act_fn),
                        fc2 = Dense(hidden_dim => hidden_dim),
                    ),
                    +
                )
            end
            push!(layers, blk_sym => blk)
        end
        if use_norm
            push!(layers, :out_norm => RMSNormLayer(hidden_dim))
        end
        push!(layers, :out_proj => Dense(hidden_dim => 2 * n_heads))
        return Chain(NamedTuple(layers))
    else
        error("未対応の arch です: $arch（\"legacy\" または \"resnet\" を指定してください）")
    end
end

function _init_multihead_bias!(b)
    length(b) > 2 || return
    C = length(b) ÷ 2
    b[1] = 0.0f0;  b[2] = 0.0f0
    b[3] = -2.0f0; b[4] = Float32(π)
    for c in 3:C
        b[2c - 1] = -2.0f0
        if C == 4
            b[2c] = c == 3 ? Float32(π / 2) : Float32(-π / 2)
        else
            b[2c] = Float32(2π * (c - 2) / (C - 1))
        end
    end
end

"""
モデルの初期化と、GPU(CUDA)への転送準備を行うヘルパー関数。
- n_heads > 1 の場合は、初期状態でヘッド 1（位相 0）を優勢にし、
  ヘッド 2（位相 π = 逆符号）以降をやや小さい振幅 (-2.0) に配置して
  初期相殺を防ぎつつ符号反転ノードを即座に学習できるようにする。
- arch == "resnet" の場合は、各残差ブロック出口 (fc2) の重みを 0.2/√n_blocks 倍、
  バイアスを 0 に初期化して、多段化時の初期出力膨張を防ぐ。
"""
function initialize_model(model, rng::AbstractRNG)
    # Luxでは、パラメータ(ps)と状態(st)を明示的に初期化します
    ps, st = Lux.setup(rng, model)
    if haskey(ps, :layer_4) && haskey(ps.layer_4, :bias)
        _init_multihead_bias!(ps.layer_4.bias)
    elseif haskey(ps, :out_proj)
        # 残差ブロック数を数えて fc2 を小初期化
        n_blocks = count(k -> startswith(String(k), "block_"), keys(ps))
        res_scale = 0.2f0 / sqrt(Float32(max(n_blocks, 1)))
        for k in keys(ps)
            if startswith(String(k), "block_")
                blk_ps = getproperty(ps, k)
                blk_ps.fc2.weight .*= res_scale
                blk_ps.fc2.bias   .= 0.0f0
            end
        end
        if haskey(ps.out_proj, :bias)
            _init_multihead_bias!(ps.out_proj.bias)
        end
    end
    return ps, st
end

"""
出力 [2*C, n_walkers] から複素 Log-Sum-Exp  log(Σ_{c=1}^C exp(u_c + i v_c)) を計算する。
C == 1 のときは u_1 + i v_1 に厳密一致。
"""
function _complex_logsumexp(outputs)
    if size(outputs, 1) == 2
        return outputs[1, :] .+ 1.0f0im .* outputs[2, :]
    end
    u = outputs[1:2:end, :]                         # [C, nb]
    v = outputs[2:2:end, :]                         # [C, nb]
    m = maximum(u; dims = 1)                        # [1, nb]
    e = exp.((u .- m) .+ 1.0f0im .* v)              # [C, nb] ComplexF32
    s = sum(e; dims = 1)                            # [1, nb] ComplexF32
    return vec(m .+ log.(s))                        # [nb]    ComplexF32
end

"""
与えられた入力に対して、複素数の波動関数を評価する関数
"""
function eval_complex_network(model, inputs, ps::ComponentVector, st)
    # 入力は [n_modes, 3, n_walkers] の形状を想定
    outputs, _ = Lux.apply(model, log.(1 .+ inputs), ps, st)
    return _complex_logsumexp(outputs)
end

function eval_complex_network_real(model, inputs, ps::ComponentVector, st)
    return real.(eval_complex_network(model, inputs, ps, st))
end

function eval_complex_network_imag(model, inputs, ps::ComponentVector, st)
    return imag.(eval_complex_network(model, inputs, ps, st))
end

"""
3モードで学習した ps_old (ComponentVector) の重みを、
11モード用に新しく初期化した ps_new に移植する。
- layer_2: Dense(入力→hidden)。列をオフセット付きでコピー、新規列はゼロ
- layer_3: Dense(hidden→2)。そのままコピー
"""
function expand_params(ps_old::ComponentVector, k_max_old::Int, k_max_new::Int,
                       model_new, rng = Random.default_rng())
    n_old = 2 * k_max_old + 1
    n_new = 2 * k_max_new + 1
    offset = k_max_new - k_max_old

    # 通常どおり初期化 (構造を得るため)
    ps_new, st_new = Lux.setup(rng, model_new)
    ps_new = ComponentVector{Float32}(ps_new)

    if haskey(ps_old, :layer_2)
        # --- legacy: layer_2 (入力→hidden), layer_3, layer_4 ---
        W_old = ps_old.layer_2.weight
        ps_new.layer_2.weight .= 0.0f0
        for s in 1:3, m in 1:n_old 
            col_old = (s - 1) * n_old + m
            col_new = (s - 1) * n_new + m + offset
            ps_new.layer_2.weight[:, col_new] .= W_old[:, col_old]
        end
        ps_new.layer_2.bias .= ps_old.layer_2.bias
        ps_new.layer_3.weight .= ps_old.layer_3.weight
        ps_new.layer_3.bias   .= ps_old.layer_3.bias
        ps_new.layer_4.weight .= ps_old.layer_4.weight
        ps_new.layer_4.bias   .= ps_old.layer_4.bias
    elseif haskey(ps_old, :in_proj)
        # --- resnet: in_proj の列をオフセットコピー、残差ブロック・出力層はそのままコピー ---
        W_old = ps_old.in_proj.weight
        ps_new.in_proj.weight .= 0.0f0
        for s in 1:3, m in 1:n_old
            col_old = (s - 1) * n_old + m
            col_new = (s - 1) * n_new + m + offset
            ps_new.in_proj.weight[:, col_new] .= W_old[:, col_old]
        end
        ps_new.in_proj.bias .= ps_old.in_proj.bias
        for k in keys(ps_old)
            k == :in_proj && continue
            if haskey(ps_new, k)
                getproperty(ps_new, k) .= getproperty(ps_old, k)
            end
        end
    else
        error("expand_params: 未対応のパラメータ構造です: $(keys(ps_old))")
    end

    return ps_new, st_new
end

struct JastrowIndex{V<:AbstractVector{Int}}
    n::Int
    lin::V              # 上三角 (i ≤ j) の列優先線形インデックス (j-1)n + i
end
 
JastrowIndex(n::Int) = JastrowIndex(n, [(j - 1) * n + i for j in 1:n for i in 1:j])
to_gpu(ji::JastrowIndex) = JastrowIndex(ji.n, CuArray(ji.lin))
npair(ji::JastrowIndex) = length(ji.lin)
 
# ------------------------------------------------------------
# θ → U (パラメータ更新ごとに1回。カーネル1回の散布)
# ------------------------------------------------------------
function build_U(J::AbstractVector{T}, ji::JastrowIndex) where {T}
    U = fill!(similar(J, ji.n, ji.n), zero(T))
    U[ji.lin] .= J
    return U
end
 
@inline packed(i::Int, j::Int) = j * (j - 1) ÷ 2 + i          # θ 上の番号 (i ≤ j)

# 旧セル番号 → 新セル番号 (スピンブロックごとにずらす)
@inline function cellmap(c::Int, k_old::Int, k_new::Int)
    L_old = 2k_old + 1; L_new = 2k_new + 1
    s = (c - 1) ÷ L_old            # 0,1,2
    m = (c - 1) % L_old + 1        # 1..L_old
    return s * L_new + m + (k_new - k_old)
end

function expand_jastrow(θ_old, k_old::Int, k_new::Int;
                        s_old::Real = 1, s_new::Real = 1)
    n_old = 3 * (2k_old + 1)
    n_new = 3 * (2k_new + 1)
    θ_new = zeros(Float32, n_new * (n_new + 1) ÷ 2)
    r = Float32((s_new / s_old)^2)
    for j in 1:n_old, i in 1:j
        a = cellmap(i, k_old, k_new)
        b = cellmap(j, k_old, k_new)
        θ_new[packed(a, b)] = θ_old[packed(i, j)] * r
    end
    
    return θ_new
end

# 占有数 → スケール済み入力 [n, cols]
scaled_input(states::AbstractArray{Float32,3}, s::Real) =
    reshape(states, :, size(states, 3)) ./ Float32(s)

# ------------------------------------------------------------
# 評価: log ψ_J = xᵀ U x  (特徴行列なし)
# ------------------------------------------------------------
function jastrow_logpsi(states::AbstractArray, U::AbstractMatrix, s::Real) 
    X = states ./ Float32(s)
    vec(sum((U * X) .* X, dims = 1))
end
 
# ------------------------------------------------------------
# SR 用: O_J [npair, nb]  (サンプルした配置についてのみ呼ぶ)
# ------------------------------------------------------------
function jastrow_O(states::AbstractMatrix, ji::JastrowIndex, s::Real)
    X = states ./ Float32(s)
    n, nb = size(X)
    outer = reshape(X, n, 1, nb) .* reshape(X, 1, n, nb)       # outer[i,j,b] = x_i x_j
    return reshape(outer, n * n, nb)[ji.lin, :]                # 上三角の行だけ
end

"""
与えられた入力に対して、複素数の波動関数を評価する関数
"""
function eval_complex_network(model, inputs, nqs_params::NqsParametersWithJastrow, st)
    # 入力は [n_modes, 3, n_walkers] の形状を想定
    outputs, _ = Lux.apply(model, log.(1 .+ inputs), nqs_params.nqs_params, st)
    log_psi_nqs = _complex_logsumexp(outputs)

    # jastrow_logpsi 内で s = N/3 で1回だけ割る（jastrow_O と同じ s^{-2} スケーリング）
    X = reshape(inputs, :, size(inputs, 3))
    log_psi_jastrow = jastrow_logpsi(X, nqs_params.U, nqs_params.N / 3)

    if nqs_params.marshall_sign
        # 反強磁性スピン1一重項の厳密基準符号 (-1)^{N_+}, N_+ = Σ_l n_{l, +1}
        # inputs の形状は [n_modes, 3, n_walkers]（スピン index 3 が m = +1）
        n_plus = dropdims(sum(@view(inputs[:, 3, :]); dims = 1); dims = 1)
        return log_psi_nqs .+ log_psi_jastrow .+ (1.0f0im * Float32(π)) .* n_plus
    end

    return log_psi_nqs .+ log_psi_jastrow
end

function eval_complex_network_real(model, inputs, nqs_params::NqsParametersWithJastrow, st)
    return real.(eval_complex_network(model, inputs, nqs_params, st))
end

function eval_complex_network_imag(model, inputs, nqs_params::NqsParametersWithJastrow, st)
    return imag.(eval_complex_network(model, inputs, nqs_params, st))
end

"""
保存処理 学習完了後やチェックポイント
"""
function save_nqs_model(dirname, epoch, ps_gpu, st_gpu)
    # 1. GPU (CuArray) から CPU (標準のArray) へ変換
    ps_cpu = fmap(Array, ps_gpu)
    st_cpu = fmap(Array, st_gpu)
    
    # 2. JLD2でファイルに保存
    num_params = Lux.parameterlength(ps_cpu)
    filename = dirname * "/nqs_model_$(num_params)_epoch$(epoch).jld2"
    @save filename ps_cpu st_cpu
    println("モデルを $(filename) に保存しました。")
end

"""
読み込み処理 計算の再開やデータ解析時
"""
function load_nqs_model(filename)
    # 1. JLD2ファイルからCPUメモリへ読み込み
    @load filename ps_cpu st_cpu
    
    println("モデルを $(filename) から読み込みました。")
    return ps_cpu, st_cpu
end

"""
ジャストローパラメータ保存処理 学習完了後やチェックポイント
"""
function save_jastrow(dirname, epoch, J_gpu)
    # 1. GPU (CuArray) から CPU (標準のArray) へ変換
    J_cpu = fmap(Array, J_gpu)
    
    # 2. JLD2でファイルに保存
    num_params = length(J_cpu)
    filename = dirname * "/jastrow_$(num_params)_epoch$(epoch).jld2"
    @save filename J_cpu
    println("ジャストローパラメータを $(filename) に保存しました。")
end

"""
ジャストローパラメータ読み込み処理 計算の再開やデータ解析時
"""
function load_jastrow(filename)
    # 1. JLD2ファイルからCPUメモリへ読み込み
    @load filename J_cpu
    
    println("ジャストローパラメータを $(filename) から読み込みました。")
    return J_cpu
end

end # module Model