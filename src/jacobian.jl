"""
manual_jacobian.jl — 対数微分行列 Ō の閉形式バッチ計算

【目的】
SR に必要な Ō_k(x) = conj(∂_k log ψ(x)) を、Zygote の逆伝播 (出力ごとに1回、
チャンクあたり数千回) の代わりに、行列演算数回で一括計算する。
測定: Zygote 版 ~3 s/chunk → 本実装は GEMM/broadcast のみで ~10 ms オーダー。

【対象アーキテクチャ】
    FlattenLayer → Dense(n_in → n_h, σ) → Dense(n_h → 2)
    出力: out[1] = log|ψ|, out[2] = arg ψ,  log ψ = out[1] + i·out[2]

【導出】
    z = W₁x + b₁,  h = σ(z),  out = W₂h + b₂
    ∂out_α/∂W₁[i,j] = W₂[α,i]·σ'(z_i)·x_j
    ∂out_α/∂b₁[i]   = W₂[α,i]·σ'(z_i)
    ∂out_α/∂W₂[α,j] = h_j          (他成分は0)
    ∂out_α/∂b₂[α]   = 1            (他成分は0)
    log ψ = out₁ + i·out₂ なので、複素微分は α=1 成分 + i·(α=2 成分)。

【規約B (既存 optimise.jl と同じ「共役済み」)】
    Ō = conj(∂ log ψ) を直接構築する:
        D̄ = (W₂[1,:] − i·W₂[2,:]) ⊙ σ'(z)      ← ここのマイナスが共役
    Ō_W₁[i,j] = D̄_i x_j,  Ō_b₁ = D̄,
    Ō_W₂[1,j] = h_j,  Ō_W₂[2,j] = −i·h_j,  Ō_b₂ = (1, −i)

【パラメータ順序 (ComponentVector と一致させること)】
    ps = [layer_2.weight (vec, column-major), layer_2.bias,
          layer_3.weight (vec, column-major), layer_3.bias]
    Julia の reshape/vec は column-major なので、[n_h, n_in, nb] を
    [n_h*n_in, nb] に reshape すれば vec(W₁) と同順になる。

【★ 要調整】
    - σ と σ' : model.jl の活性化関数に合わせる (下は tanh の例)
    - 層名 layer_2 / layer_3 : keys(ps) で確認
"""

using CUDA
using NNlib
using LinearAlgebra
using Combinatorics

# ★ 活性化関数とその微分 (model.jl に合わせて変更)
@inline act_relu(z) = relu(z)
@inline dact_relu(z) = z > 0 ? one(z) : zero(z)
@inline act(z)  = tanh_fast(z)
@inline dact_from_h(h) = 1 - h^2     # tanh: σ' = 1 − h² (h = σ(z) から計算できる)

function _act_and_deriv(z, act_name::AbstractString)
    s = lowercase(strip(act_name))
    if s == "tanh"
        a = tanh_fast.(z)
        return a, 1.0f0 .- a .* a
    elseif s in ("silu", "swish")
        sig = NNlib.sigmoid.(z)
        a = z .* sig
        da = sig .* (1.0f0 .+ z .* (1.0f0 .- sig))
        return a, da
    else
        error("compute_O_bar: 未対応の活性化関数です: $act_name")
    end
end

function _rmsnorm_forward(x, scale, eps::Float32 = 1.0f-6)
    d = Float32(size(x, 1))
    ms = sum(x .* x; dims = 1) ./ d
    inv_rms = Float32(1) ./ sqrt.(ms .+ eps)
    xhat = x .* inv_rms
    y = scale .* xhat
    return y, xhat, inv_rms
end

function _rmsnorm_backward(g, scale, xhat, inv_rms)
    d = Float32(size(xhat, 1))
    O_scale = g .* xhat
    g_tilde = g .* scale
    c = sum(g_tilde .* xhat; dims = 1) ./ d
    g_x = (g_tilde .- xhat .* c) .* inv_rms
    return O_scale, g_x
end

@inline function _outer_jacobian(g, x)
    n_out, nb = size(g)
    n_in = size(x, 1)
    return reshape(reshape(g, n_out, 1, nb) .* reshape(ComplexF32.(x), 1, n_in, nb), n_out * n_in, nb)
end

function _output_head_backward(out, W_out, H_last)
    n_out, nb = size(out)
    H_last_c = ComplexF32.(H_last)
    if n_out == 2
        logψ = out[1, :] .+ 1.0f0im .* out[2, :]
        g_out = similar(H_last_c, ComplexF32, 2, nb)
        g_out[1, :] .= 1.0f0 + 0.0f0im
        g_out[2, :] .= 0.0f0 + 1.0f0im
    else
        u = out[1:2:end, :]                             # [C, nb]
        v = out[2:2:end, :]                             # [C, nb]
        m = maximum(u; dims = 1)                        # [1, nb]
        e = exp.((u .- m) .+ 1.0f0im .* v)              # [C, nb] ComplexF32
        s = sum(e; dims = 1)                            # [1, nb] ComplexF32
        logψ = vec(m .+ log.(s))                        # [nb]    ComplexF32
        w = e ./ s                                      # [C, nb] 複素 softmax 重み

        g_out = similar(w, ComplexF32, n_out, nb)
        g_out[1:2:end, :] .= w
        g_out[2:2:end, :] .= 1.0f0im .* w
    end

    g_last = transpose(ComplexF32.(W_out)) * g_out      # [d, nb]
    O_Wout = _outer_jacobian(g_out, H_last)
    O_bout = g_out
    return logψ, g_last, O_Wout, O_bout
end

function _branch_forward(h, br_ps, activation::AbstractString, use_norm::Bool)
    if use_norm
        u_in, xhat, inv_rms = _rmsnorm_forward(h, br_ps.norm.scale)
    else
        u_in, xhat, inv_rms = h, nothing, nothing
    end
    z1 = br_ps.fc1.weight * u_in .+ br_ps.fc1.bias
    a1, da1 = _act_and_deriv(z1, activation)
    out = br_ps.fc2.weight * a1 .+ br_ps.fc2.bias
    return out, (u_in = u_in, xhat = xhat, inv_rms = inv_rms, a1 = a1, da1 = da1)
end

function _branch_backward(g_top, br_ps, cache, use_norm::Bool)
    O_W2 = _outer_jacobian(g_top, cache.a1)
    O_b2 = g_top
    g_a1 = transpose(ComplexF32.(br_ps.fc2.weight)) * g_top

    g_z1 = g_a1 .* ComplexF32.(cache.da1)
    O_W1 = _outer_jacobian(g_z1, cache.u_in)
    O_b1 = g_z1
    g_in = transpose(ComplexF32.(br_ps.fc1.weight)) * g_z1

    MT = typeof(O_W2)
    if use_norm
        O_norm, g_h = _rmsnorm_backward(g_in, br_ps.norm.scale, cache.xhat, cache.inv_rms)
        return MT[O_norm, O_W1, O_b1, O_W2, O_b2], g_h
    else
        return MT[O_W1, O_b1, O_W2, O_b2], g_in
    end
end

function _dual_head_forward_backward(h, dh_ps, activation::AbstractString)
    use_norm = haskey(dh_ps.amp, :norm)
    u, c_amp   = _branch_forward(h, dh_ps.amp,   activation, use_norm)  # [C, nb]
    v, c_phase = _branch_forward(h, dh_ps.phase, activation, use_norm)  # [C, nb]
    C, nb = size(u)

    if C == 1
        logψ = u[1, :] .+ 1.0f0im .* v[1, :]
        g_u = similar(u, ComplexF32, 1, nb)
        g_v = similar(v, ComplexF32, 1, nb)
        g_u .= 1.0f0 + 0.0f0im
        g_v .= 0.0f0 + 1.0f0im
    else
        m = maximum(u; dims = 1)
        e = exp.((u .- m) .+ 1.0f0im .* v)
        s = sum(e; dims = 1)
        logψ = vec(m .+ log.(s))
        w = e ./ s
        g_u = w
        g_v = 1.0f0im .* w
    end

    O_amp,   g_h_amp   = _branch_backward(g_u, dh_ps.amp,   c_amp,   use_norm)
    O_phase, g_h_phase = _branch_backward(g_v, dh_ps.phase, c_phase, use_norm)
    return logψ, (g_h_amp .+ g_h_phase), vcat(O_amp, O_phase)
end

# ============================================================
# 前向き + 手書き Jacobian (非共役 O = ∂ log ψ / ∂θ)
#   inputs       :: AbstractMatrix{Float32} [3*n_modes, nb]
#   activation   :: "tanh" または "silu"（arch == "resnet" で使用）
#   feature_mode :: "log" (3 ch/モード) または "phys" (8 ch/モード)
#   n_scale      :: feature_mode == "phys" 時の線形スケーリング基準（粒子数 N）
#   戻り値: Ō [n_params, nb] ComplexF32,  logψ [nb] ComplexF32
# ============================================================
function compute_O_bar(inputs::AbstractMatrix{Float32}, ps;
                       activation::AbstractString = "tanh",
                       feature_mode::AbstractString = "log",
                       n_scale::Real = 1.0f0)
    if haskey(ps, :out_proj) || haskey(ps, :dual_head)
        return _compute_O_bar_resnet(inputs, ps, activation, feature_mode, Float32(n_scale))
    else
        return _compute_O_bar_legacy(inputs, ps)
    end
end

function _compute_O_bar_legacy(inputs::AbstractMatrix{Float32}, ps)
    inputs = log.(1 .+ inputs)
    W1 = ps.layer_2.weight;  b1 = ps.layer_2.bias
    W2 = ps.layer_3.weight;  b2 = ps.layer_3.bias
    W3 = ps.layer_4.weight;  b3 = ps.layer_4.bias

    # ---- 前向き ----
    H1  = act.(W1 * inputs .+ b1)
    U   = act.(W2 * H1 .+ b2)       # SkipConnection
    H2  = U .+ H1                   # SkipConnection
    out = W3 * H2 .+ b3             # [2*n_heads, nb]

    # ---- 出力ヘッド（n_heads = 1 または複素 Log-Sum-Exp）の逆向き ----
    logψ, ḡ2, O_W3, O_b3 = _output_head_backward(out, W3, H2)

    # ---- 隠れ層の逆向き ----
    D̄a = ḡ2 .* ComplexF32.(dact_from_h.(U))             # SkipConnection
    Ḡ1 = transpose(ComplexF32.(W2)) * D̄a .+ ḡ2          # SkipConnection
    D̄1 = Ḡ1 .* ComplexF32.(dact_from_h.(H1))

    O_W1 = _outer_jacobian(D̄1, inputs)
    O_b1 = D̄1
    O_W2 = _outer_jacobian(D̄a, H1)
    O_b2 = D̄a

    Ō = vcat(O_W1, O_b1, O_W2, O_b2, O_W3, O_b3)
    return Ō, logψ
end

function _compute_O_bar_resnet(inputs::AbstractMatrix{Float32}, ps,
                               activation::AbstractString,
                               feature_mode::AbstractString,
                               n_scale::Float32)
    feat_sym = resolve_feature_mode(feature_mode)
    if feat_sym === :log
        x = log.(1.0f0 .+ inputs)
    else
        n_in_raw, nb = size(inputs)
        n_modes = n_in_raw ÷ 3
        x = encode_nqs_features(reshape(inputs, n_modes, 3, nb), feat_sym, n_scale)
    end
    W_in = ps.in_proj.weight;  b_in = ps.in_proj.bias
    is_dual = haskey(ps, :dual_head)

    block_keys = [k for k in keys(ps) if startswith(String(k), "block_")]
    n_blocks = length(block_keys)
    use_norm = is_dual ? haskey(ps.dual_head.amp, :norm) : haskey(ps, :out_norm)

    # ---- 前向き（各残差ブロックの中間値をキャッシュ。通常2層型と SwiGLU ゲート型を自動判別） ----
    h = W_in * x .+ b_in                                # [d, nb]
    cache_u       = Vector{Any}(undef, n_blocks)
    cache_xhat    = Vector{Any}(undef, n_blocks)
    cache_inv_rms = Vector{Any}(undef, n_blocks)
    cache_a1      = Vector{Any}(undef, n_blocks)
    cache_da1     = Vector{Any}(undef, n_blocks)
    cache_ag      = Vector{Any}(undef, n_blocks)
    cache_zv      = Vector{Any}(undef, n_blocks)

    for (bi, bk) in enumerate(block_keys)
        blk = getproperty(ps, bk)
        if use_norm
            u, xhat, inv_rms = _rmsnorm_forward(h, blk.norm.scale)
            cache_xhat[bi] = xhat
            cache_inv_rms[bi] = inv_rms
        else
            u = h
        end
        cache_u[bi] = u
        if haskey(blk, :fc_uv)
            z = blk.fc_uv.weight * u .+ blk.fc_uv.bias
            d_ff = size(blk.fc2.weight, 2)
            zg = z[1:d_ff, :]
            zv = z[(d_ff + 1):(2 * d_ff), :]
            ag, dag = _act_and_deriv(zg, activation)
            m = ag .* zv
            cache_a1[bi]  = m
            cache_da1[bi] = dag
            cache_ag[bi]  = ag
            cache_zv[bi]  = zv
            h = h .+ (blk.fc2.weight * m .+ blk.fc2.bias)
        else
            z1 = blk.fc1.weight * u .+ blk.fc1.bias
            a1, da1 = _act_and_deriv(z1, activation)
            cache_a1[bi]  = a1
            cache_da1[bi] = da1
            h = h .+ (blk.fc2.weight * a1 .+ blk.fc2.bias)
        end
    end

    # ---- 出力ヘッド（単一ヘッドまたは振幅・位相分離デュアルヘッド） ----
    if is_dual
        logψ, g, O_head_parts = _dual_head_forward_backward(h, ps.dual_head, activation)
        MT = eltype(O_head_parts)
    else
        W_out = ps.out_proj.weight; b_out = ps.out_proj.bias
        if use_norm
            h_out, out_xhat, out_inv_rms = _rmsnorm_forward(h, ps.out_norm.scale)
        else
            h_out = h
        end
        out = W_out * h_out .+ b_out
        logψ, g, O_Wout, O_bout = _output_head_backward(out, W_out, h_out)
        MT = typeof(O_Wout)
        if use_norm
            O_out_norm, g = _rmsnorm_backward(g, ps.out_norm.scale, out_xhat, out_inv_rms)
            O_head_parts = MT[O_out_norm, O_Wout, O_bout]
        else
            O_head_parts = MT[O_Wout, O_bout]
        end
    end

    O_blocks = Vector{Vector{MT}}(undef, n_blocks)
    for bi in n_blocks:-1:1
        blk = getproperty(ps, block_keys[bi])
        # fc2: h_next = h_prev + W2 * a1 + b2
        O_W2 = _outer_jacobian(g, cache_a1[bi])
        O_b2 = g
        g_a1 = transpose(ComplexF32.(blk.fc2.weight)) * g

        if haskey(blk, :fc_uv)
            # SwiGLU: m = ag ⊙ zv, ag = σ(zg)
            g_zg = g_a1 .* ComplexF32.(cache_da1[bi] .* cache_zv[bi])
            g_zv = g_a1 .* ComplexF32.(cache_ag[bi])
            g_z  = vcat(g_zg, g_zv)
            O_W1 = _outer_jacobian(g_z, cache_u[bi])
            O_b1 = g_z
            g_u  = transpose(ComplexF32.(blk.fc_uv.weight)) * g_z
        else
            # 通常2層型: a1 = σ(z1)
            g_z1 = g_a1 .* ComplexF32.(cache_da1[bi])
            O_W1 = _outer_jacobian(g_z1, cache_u[bi])
            O_b1 = g_z1
            g_u  = transpose(ComplexF32.(blk.fc1.weight)) * g_z1
        end

        if use_norm
            O_scale, g_branch = _rmsnorm_backward(g_u, blk.norm.scale, cache_xhat[bi], cache_inv_rms[bi])
            O_blocks[bi] = MT[O_scale, O_W1, O_b1, O_W2, O_b2]
            g = g .+ g_branch
        else
            O_blocks[bi] = MT[O_W1, O_b1, O_W2, O_b2]
            g = g .+ g_u
        end
    end

    # in_proj: h0 = W_in * x + b_in
    O_Win = _outer_jacobian(g, x)
    O_bin = g

    # ComponentVector と厳密一致する順序で結合
    O_parts = MT[O_Win, O_bin]
    for bi in 1:n_blocks
        append!(O_parts, O_blocks[bi])
    end
    append!(O_parts, O_head_parts)

    Ō = reduce(vcat, O_parts)
    return Ō, logψ
end


