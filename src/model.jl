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
JastrowIndex, to_gpu, npair, jastrow_length, build_U, build_U_and_b, jastrow_O, jastrow_logpsi, NqsParametersWithJastrow, 
save_jastrow, load_jastrow, RMSNormLayer, MomentumFeatureLayer, DualBranchHead, GatedMLPBlock, resolve_activation, resolve_feature_mode, encode_nqs_features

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

"""特徴量モード名 ("log" / "phys") を Symbol に変換する"""
function resolve_feature_mode(name::AbstractString)
    s = lowercase(strip(name))
    if s == "log"
        return :log
    elseif s == "phys"
        return :phys
    else
        error("未対応の feature_mode です: $name（\"log\" または \"phys\" を指定してください）")
    end
end
resolve_feature_mode(sym::Symbol) = (sym === :log || sym === :phys) ? sym : error("未対応の feature_mode です: $sym")

"""
波数空間の占有数テンソル inputs [n_modes, 3, nb] を NN 入力行列 [D_in, nb] に変換する。
- :log  : log(1 + n_{k,m}) のみ（D_in = 3 * n_modes、従来互換）
- :phys : 1モードあたり 8 チャネル（D_in = 8 * n_modes）
          1..3: log(1 + n_{k,m})
          4..6: n_{k,m} / N
          7   : log(1 + Σ_m n_{k,m})
          8   : ((n_{k,+1} - n_{k,-1}) / N)^2
"""
function encode_nqs_features(inputs::AbstractArray{Float32, 3}, mode::Symbol, n_scale::Float32)
    nb = size(inputs, 3)
    if mode === :log
        return reshape(log.(1.0f0 .+ inputs), :, nb)
    elseif mode === :phys
        invN  = 1.0f0 / max(n_scale, 1.0f0)
        f_log = log.(1.0f0 .+ inputs)                                       # [n_modes, 3, nb]
        f_lin = inputs .* invN                                              # [n_modes, 3, nb]
        f_nk  = log.(1.0f0 .+ sum(inputs; dims = 2))                        # [n_modes, 1, nb]
        mk    = @view(inputs[:, 3:3, :]) .- @view(inputs[:, 1:1, :])        # [n_modes, 1, nb]
        f_mk2 = (mk .* invN) .^ 2                                           # [n_modes, 1, nb]
        return reshape(cat(f_log, f_lin, f_nk, f_mk2; dims = 2), :, nb)     # [8 * n_modes, nb]
    else
        error("未対応の feature_mode です: $mode")
    end
end

"""
パラメータなしの入力特徴量エンコーダ層（Lux.Chain の先頭に配置）。
"""
struct MomentumFeatureLayer <: Lux.AbstractLuxLayer
    mode::Symbol
    n_scale::Float32
end
MomentumFeatureLayer(mode::AbstractString, n_scale::Real) =
    MomentumFeatureLayer(resolve_feature_mode(mode), Float32(n_scale))

Lux.initialparameters(::AbstractRNG, ::MomentumFeatureLayer) = NamedTuple()
Lux.initialstates(::AbstractRNG, ::MomentumFeatureLayer) = NamedTuple()
Lux.parameterlength(::MomentumFeatureLayer) = 0
Lux.statelength(::MomentumFeatureLayer) = 0

function (l::MomentumFeatureLayer)(inputs::AbstractArray{Float32, 3}, ps, st)
    return encode_nqs_features(inputs, l.mode, l.n_scale), st
end

"""
振幅ブランチ (amp: u_1..u_C) と位相ブランチ (phase: v_1..v_C) を分離した最終出力ヘッド。
共有 ResNet 幹の出力 h [hidden_dim, nb] から独立な正規化・非線形層を経て u, v を生成し、
_complex_logsumexp と互換な交互配列 [2*C, nb]（奇数行 u_c, 偶数行 v_c）として返す。
"""
struct DualBranchHead{A, P} <: Lux.AbstractLuxLayer
    amp::A
    phase::P
    n_heads::Int
end

function build_dual_branch_head(hidden_dim::Int, n_heads::Int, act_fn, use_norm::Bool)
    d_head = max(hidden_dim ÷ 2, 8)
    if use_norm
        amp = Chain(;
            norm = RMSNormLayer(hidden_dim),
            fc1  = Dense(hidden_dim => d_head, act_fn),
            fc2  = Dense(d_head => n_heads),
        )
        phase = Chain(;
            norm = RMSNormLayer(hidden_dim),
            fc1  = Dense(hidden_dim => d_head, act_fn),
            fc2  = Dense(d_head => n_heads),
        )
    else
        amp = Chain(;
            fc1 = Dense(hidden_dim => d_head, act_fn),
            fc2 = Dense(d_head => n_heads),
        )
        phase = Chain(;
            fc1 = Dense(hidden_dim => d_head, act_fn),
            fc2 = Dense(d_head => n_heads),
        )
    end
    return DualBranchHead(amp, phase, n_heads)
end

function Lux.initialparameters(rng::AbstractRNG, l::DualBranchHead)
    return (
        amp   = Lux.initialparameters(rng, l.amp),
        phase = Lux.initialparameters(rng, l.phase),
    )
end

function Lux.initialstates(rng::AbstractRNG, l::DualBranchHead)
    return (
        amp   = Lux.initialstates(rng, l.amp),
        phase = Lux.initialstates(rng, l.phase),
    )
end

Lux.parameterlength(l::DualBranchHead) = Lux.parameterlength(l.amp) + Lux.parameterlength(l.phase)
Lux.statelength(l::DualBranchHead) = Lux.statelength(l.amp) + Lux.statelength(l.phase)

function (l::DualBranchHead)(h::AbstractMatrix, ps, st)
    u, st_amp   = l.amp(h, ps.amp, st.amp)          # [C, nb]
    v, st_phase = l.phase(h, ps.phase, st.phase)    # [C, nb]
    C, nb = size(u)
    uv = cat(reshape(u, 1, C, nb), reshape(v, 1, C, nb); dims = 1)
    return reshape(uv, 2 * C, nb), (amp = st_amp, phase = st_phase)
end

"""
SwiGLU / GEGLU 型の乗算ゲート付き残差ブランチ層（SkipConnection 内で使用）。
入力 h [d, nb] → (任意: RMSNorm) → fc_uv: Dense(d => 2*d_ff) → [z_g; z_v]
→ m = act(z_g) ⊙ z_v → fc2: Dense(d_ff => d)。
単一 GEMM (fc_uv) でゲートと値を同時計算するため GPU 上で高速かつ粒子占有数の高次積を表現できる。
"""
struct GatedMLPBlock{N, F1, F2, A} <: Lux.AbstractLuxLayer
    norm::N
    fc_uv::F1
    fc2::F2
    act_fn::A
    d_ff::Int
end

function build_gated_mlp_block(hidden_dim::Int, act_fn, use_norm::Bool; d_ff::Int = hidden_dim)
    norm_layer = use_norm ? RMSNormLayer(hidden_dim) : nothing
    fc_uv = Dense(hidden_dim => 2 * d_ff)
    fc2   = Dense(d_ff => hidden_dim)
    return GatedMLPBlock(norm_layer, fc_uv, fc2, act_fn, d_ff)
end

function Lux.initialparameters(rng::AbstractRNG, l::GatedMLPBlock)
    if l.norm === nothing
        return (
            fc_uv = Lux.initialparameters(rng, l.fc_uv),
            fc2   = Lux.initialparameters(rng, l.fc2),
        )
    else
        return (
            norm  = Lux.initialparameters(rng, l.norm),
            fc_uv = Lux.initialparameters(rng, l.fc_uv),
            fc2   = Lux.initialparameters(rng, l.fc2),
        )
    end
end

function Lux.initialstates(rng::AbstractRNG, l::GatedMLPBlock)
    if l.norm === nothing
        return (
            fc_uv = Lux.initialstates(rng, l.fc_uv),
            fc2   = Lux.initialstates(rng, l.fc2),
        )
    else
        return (
            norm  = Lux.initialstates(rng, l.norm),
            fc_uv = Lux.initialstates(rng, l.fc_uv),
            fc2   = Lux.initialstates(rng, l.fc2),
        )
    end
end

function Lux.parameterlength(l::GatedMLPBlock)
    n_norm = l.norm === nothing ? 0 : Lux.parameterlength(l.norm)
    return n_norm + Lux.parameterlength(l.fc_uv) + Lux.parameterlength(l.fc2)
end

function Lux.statelength(l::GatedMLPBlock)
    n_norm = l.norm === nothing ? 0 : Lux.statelength(l.norm)
    return n_norm + Lux.statelength(l.fc_uv) + Lux.statelength(l.fc2)
end

function (l::GatedMLPBlock)(h::AbstractMatrix, ps, st)
    if l.norm === nothing
        u = h
        st_norm = NamedTuple()
    else
        u, st_norm = l.norm(h, ps.norm, st.norm)
    end
    z, st_uv = l.fc_uv(u, ps.fc_uv, st.fc_uv)
    d = l.d_ff
    zg = z[1:d, :]
    zv = z[(d + 1):(2 * d), :]
    m = l.act_fn.(zg) .* zv
    y, st_fc2 = l.fc2(m, ps.fc2, st.fc2)
    st_out = l.norm === nothing ? (fc_uv = st_uv, fc2 = st_fc2) : (norm = st_norm, fc_uv = st_uv, fc2 = st_fc2)
    return y, st_out
end

struct NqsParametersWithJastrow
    nqs_params::ComponentVector{Float32}              # NQSのパラメータ
    U::AbstractMatrix{Float32}                        # ジャストロー2体パラメータ [n, n]
    b::Union{Nothing, AbstractVector{Float32}}        # ジャストロー1体線形パラメータ [n]（未使用時 nothing）
    N::Int                                            # 系の粒子数
    marshall_sign::Bool                               # true のとき反強磁性一重項の基準符号 (-1)^{N_+} を付与
end
NqsParametersWithJastrow(nqs_params, U, N) =
    NqsParametersWithJastrow(nqs_params, U, nothing, N, false)
NqsParametersWithJastrow(nqs_params, U, N, marshall_sign::Bool) =
    NqsParametersWithJastrow(nqs_params, U, nothing, N, marshall_sign)

"""
波数空間のスピン1ボゾン系向けNQSを構築する関数
- hidden_dim   : 隠れ層の幅
- n_heads      : 出力の複素 Log-Sum-Exp チャネル数（既定 1。4〜8 で符号反転ノードを滑らかに表現）
- arch         : "legacy"（従来の1段SkipConnection、旧チェックポイント互換）
                 または "resnet"（Pre-Norm 2層残差ブロック × n_blocks 段）
- n_blocks     : arch == "resnet" 時の残差ブロック数（1 以上）
- activation   : "tanh" または "silu"（arch == "resnet" で有効）
- use_norm     : true で各残差ブロック入口と出力前に RMSNorm を挿入（arch == "resnet" で有効）
- feature_mode : "log"（既定・3 ch/モード）または "phys"（物理特徴 8 ch/モード、resnet 用）
- n_scale      : feature_mode == "phys" 時の線形スケーリング基準（通常は粒子数 N）
- split_head   : true で最終出力を振幅ブランチ (amp) と位相ブランチ (phase) の 2 系統に分離（resnet 用）
- gated        : true で各残差ブロックを SwiGLU / GEGLU 型乗算ゲートブロックに置換（resnet 用）
"""
function build_momentum_nqs(k_max::Int;
                            hidden_dim::Int = 32,
                            n_heads::Int = 1,
                            arch::AbstractString = "legacy",
                            n_blocks::Int = 1,
                            activation::AbstractString = "tanh",
                            use_norm::Bool = false,
                            feature_mode::AbstractString = "log",
                            n_scale::Real = 1.0f0,
                            split_head::Bool = false,
                            gated::Bool = false)
    n_heads >= 1 || error("n_heads は 1 以上を指定してください（指定値: $n_heads）")
    n_blocks >= 1 || error("n_blocks は 1 以上を指定してください（指定値: $n_blocks）")
    n_modes = 2 * k_max + 1
    feat_sym = resolve_feature_mode(feature_mode)

    arch_norm = lowercase(strip(arch))
    if arch_norm == "legacy"
        feat_sym === :log || error("feature_mode = \"$feature_mode\" は arch = \"resnet\" で指定してください")
        !split_head || error("split_head = true は arch = \"resnet\" で指定してください")
        !gated || error("gated = true は arch = \"resnet\" で指定してください")
        input_features = n_modes * 3
        # 既存チェックポイントと完全互換の 4 層 Chain
        return Chain(
            FlattenLayer(),
            Dense(input_features => hidden_dim, tanh_fast),
            SkipConnection(Dense(hidden_dim => hidden_dim, tanh_fast), +),
            Dense(hidden_dim => 2 * n_heads)
        )
    elseif arch_norm == "resnet"
        act_fn = resolve_activation(activation)
        n_ch = feat_sym === :phys ? 8 : 3
        input_features = n_modes * n_ch
        layers = Pair{Symbol, Any}[
            :flatten => MomentumFeatureLayer(feat_sym, Float32(n_scale)),
            :in_proj => Dense(input_features => hidden_dim),
        ]
        for b in 1:n_blocks
            blk_sym = Symbol("block_", b)
            if gated
                blk = SkipConnection(build_gated_mlp_block(hidden_dim, act_fn, use_norm), +)
            elseif use_norm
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
        if split_head
            push!(layers, :dual_head => build_dual_branch_head(hidden_dim, n_heads, act_fn, use_norm))
        else
            if use_norm
                push!(layers, :out_norm => RMSNormLayer(hidden_dim))
            end
            push!(layers, :out_proj => Dense(hidden_dim => 2 * n_heads))
        end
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

function _init_dualhead_bias!(b_u, b_v)
    C = length(b_u)
    C > 1 || return
    b_u[1] = 0.0f0;  b_v[1] = 0.0f0
    b_u[2] = -2.0f0; b_v[2] = Float32(π)
    for c in 3:C
        b_u[c] = -2.0f0
        if C == 4
            b_v[c] = c == 3 ? Float32(π / 2) : Float32(-π / 2)
        else
            b_v[c] = Float32(2π * (c - 2) / (C - 1))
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
    elseif haskey(ps, :out_proj) || haskey(ps, :dual_head)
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
        if haskey(ps, :out_proj) && haskey(ps.out_proj, :bias)
            _init_multihead_bias!(ps.out_proj.bias)
        elseif haskey(ps, :dual_head)
            _init_dualhead_bias!(ps.dual_head.amp.fc2.bias, ps.dual_head.phase.fc2.bias)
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

@inline _uses_feature_layer(model) =
    hasproperty(model, :layers) && first(model.layers) isa MomentumFeatureLayer

"""
与えられた入力に対して、複素数の波動関数を評価する関数
"""
function eval_complex_network(model, inputs, ps::ComponentVector, st)
    # 入力は [n_modes, 3, n_walkers] の形状を想定
    model_in = _uses_feature_layer(model) ? inputs : log.(1 .+ inputs)
    outputs, _ = Lux.apply(model, model_in, ps, st)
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
        # --- resnet: in_proj の列をオフセットコピー（3ch / 8ch どちらにも自動対応） ---
        W_old = ps_old.in_proj.weight
        n_ch = size(W_old, 2) ÷ n_old
        ps_new.in_proj.weight .= 0.0f0
        for s in 1:n_ch, m in 1:n_old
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
jastrow_length(ji::JastrowIndex, linear::Bool = false) = linear ? npair(ji) + ji.n : npair(ji)

# ------------------------------------------------------------
# θ → U (パラメータ更新ごとに1回。カーネル1回の散布)
# ------------------------------------------------------------
function build_U(J::AbstractVector{T}, ji::JastrowIndex) where {T}
    U = fill!(similar(J, ji.n, ji.n), zero(T))
    U[ji.lin] .= @view J[1:npair(ji)]
    return U
end

function build_U_and_b(J::AbstractVector{T}, ji::JastrowIndex) where {T}
    np = npair(ji)
    U = build_U(J, ji)
    if length(J) == np
        return U, nothing
    elseif length(J) == np + ji.n
        return U, J[np+1:end]
    else
        error("Jastrow ベクトル長 $(length(J)) が期待値 $(np) または $(np + ji.n) と一致しません")
    end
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
    np_old = n_old * (n_old + 1) ÷ 2
    np_new = n_new * (n_new + 1) ÷ 2
    has_lin = length(θ_old) == np_old + n_old
    θ_new = zeros(Float32, has_lin ? np_new + n_new : np_new)
    r2 = Float32((s_new / s_old)^2)
    for j in 1:n_old, i in 1:j
        a = cellmap(i, k_old, k_new)
        b = cellmap(j, k_old, k_new)
        θ_new[packed(a, b)] = θ_old[packed(i, j)] * r2
    end
    if has_lin
        r1 = Float32(s_new / s_old)
        for i in 1:n_old
            a = cellmap(i, k_old, k_new)
            θ_new[np_new + a] = θ_old[np_old + i] * r1
        end
    end
    return θ_new
end

# 占有数 → スケール済み入力 [n, cols]
scaled_input(states::AbstractArray{Float32,3}, s::Real) =
    reshape(states, :, size(states, 3)) ./ Float32(s)

# ------------------------------------------------------------
# 評価: log ψ_J = xᵀ U x (+ bᵀ x)  (特徴行列なし)
# ------------------------------------------------------------
function jastrow_logpsi(states::AbstractArray, U::AbstractMatrix, s::Real,
                        b::Union{Nothing, AbstractVector} = nothing)
    X = states ./ Float32(s)
    lp = vec(sum((U * X) .* X, dims = 1))
    if b !== nothing
        lp = lp .+ (transpose(X) * b)
    end
    return lp
end

# ------------------------------------------------------------
# SR 用: O_J [npair (+ n), nb]  (サンプルした配置についてのみ呼ぶ)
# ------------------------------------------------------------
function jastrow_O(states::AbstractMatrix, ji::JastrowIndex, s::Real; linear::Bool = false)
    X = states ./ Float32(s)
    n, nb = size(X)
    outer = reshape(X, n, 1, nb) .* reshape(X, 1, n, nb)       # outer[i,j,b] = x_i x_j
    O_pair = reshape(outer, n * n, nb)[ji.lin, :]              # 上三角の行だけ
    return linear ? vcat(O_pair, X) : O_pair
end

"""
与えられた入力に対して、複素数の波動関数を評価する関数
"""
function eval_complex_network(model, inputs, nqs_params::NqsParametersWithJastrow, st)
    # 入力は [n_modes, 3, n_walkers] の形状を想定
    model_in = _uses_feature_layer(model) ? inputs : log.(1 .+ inputs)
    outputs, _ = Lux.apply(model, model_in, nqs_params.nqs_params, st)
    log_psi_nqs = _complex_logsumexp(outputs)

    # jastrow_logpsi 内で s = N/3 で1回だけ割る（jastrow_O と同じスケーリング）
    X = reshape(inputs, :, size(inputs, 3))
    log_psi_jastrow = jastrow_logpsi(X, nqs_params.U, nqs_params.N / 3, nqs_params.b)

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