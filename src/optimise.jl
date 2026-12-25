module Optimise

using ..Model
using CUDA
using Lux
using Zygote
using LinearAlgebra
using Statistics

export compute_SR_update, compute_jacobian, SR_update, compare_SR, compute_O_bar, minSR_update, clip_local_energy

include("jacobian.jl")

"""
ヤコビアン計算
"""
function compute_jacobian(model, states, ps_flat, st)
    n_walkers = size(states, ndims(states))

    # 1. ヤコビアン O_k(x) の計算のためのラッパー関数
    function eval_log_psi_real(p)
        # log_psi の評価 (バッチ全体)
        out = eval_complex_network_real(model, states, p, st)
        # 複素NQSの場合は、ここで実部と虚部を合成した複素数ベクトルを返す
        return out
    end

    function eval_log_psi_imag(p)
        # log_psi の評価 (バッチ全体)
        out = eval_complex_network_imag(model, states, p, st)
        # 複素NQSの場合は、ここで実部と虚部を合成した複素数ベクトルを返す
        return out
    end

    # Zygoteでヤコビアンを取得 O: [n_walkers, n_params]
    O_real = Zygote.jacobian(eval_log_psi_real, ps_flat)[1] 
    O_imag = Zygote.jacobian(eval_log_psi_imag, ps_flat)[1] 
    O_matrix = O_real .- im .* O_imag # 複素数のヤコビアン行列
    
    # 計算の都合上、転置して [n_params, n_walkers] にする
    O = transpose(O_matrix)

    return O
end

"""
SR法
"""
function SR_update(O_mean, OO_mean, OE_mean, E_mean, epoch, epsilon, epsilon2, decay, lambda_min)
    # S行列とRベクトルの構築
    S = real.(OO_mean .- conj.(O_mean) * transpose(O_mean))          # S_kl
    R = real.(OE_mean .- O_mean .* E_mean)

    # 正則化（対角成分を少し底上げして逆行列計算を安定化）
    lambda = max(epsilon * decay^epoch, lambda_min) 
    S_reg = S + lambda .* I + epsilon2 .* Diagonal(S)

    # 連立方程式 S * Δp = R を解く
    delta_p = S_reg \ R

    return delta_p
end

"""
SR法によるパラメータ更新ベクトルを計算する
"""
function compare_SR(model, ps_flat, st, states, E_loc, O_mean, OO_mean, OE_mean, E_mean)
    n_walkers = size(states, ndims(states))

    # S行列とRベクトルの構築
    S_chunked = real.(OO_mean .- conj.(O_mean) * transpose(O_mean)) 
    R_chunked = real.(OE_mean .- O_mean .* E_mean)

    # 1. ヤコビアン O_k(x) の計算のためのラッパー関数
    function eval_log_psi_real(p)
        # log_psi の評価 (バッチ全体)
        out = eval_complex_network_real(model, states, p, st)
        # 複素NQSの場合は、ここで実部と虚部を合成した複素数ベクトルを返す
        return out
    end

    function eval_log_psi_imag(p)
        # log_psi の評価 (バッチ全体)
        out = eval_complex_network_imag(model, states, p, st)
        # 複素NQSの場合は、ここで実部と虚部を合成した複素数ベクトルを返す
        return out
    end

    # Zygoteでヤコビアンを取得 O: [n_walkers, n_params]
    O_real = Zygote.jacobian(eval_log_psi_real, ps_flat)[1] 
    O_imag = Zygote.jacobian(eval_log_psi_imag, ps_flat)[1] 
    O_matrix = O_real .- im .* O_imag # 複素数のヤコビアン行列
    
    # 計算の都合上、転置して [n_params, n_walkers] にする
    O = transpose(O_matrix)

    # 2. 中心化（平均を引いてゆらぎにする）
    O_mean = sum(O, dims=2) ./ n_walkers
    O_centered = O .- O_mean
    E_mean = sum(E_loc) ./ n_walkers
    E_centerd = E_loc .- E_mean


    # 3. S行列とFベクトルの構築
    # O_centered * O_centered' はパラメータ次元の行列になる
    S_old = real.((conj.(O_centered) * transpose(O_centered)) ./ n_walkers)
    
    # E_centerd は1次元配列なので、O_centeredとの積でベクトルになる
    R_old = real.((transpose.(O) * E_centerd) ./ n_walkers)

    @assert isapprox(S_chunked, S_old; rtol=1e-5)
    @assert isapprox(R_chunked, R_old; rtol=1e-5)

    exit()
end


"""
SR法によるパラメータ更新ベクトルを計算する
"""
function compute_SR_update(model, ps_flat, st, states, E_loc, epoch, epsilon=0.01f0, epsilon2=0.f0, decay=0.999f0, lambda_min=1f-6)
    n_walkers = size(states, ndims(states))

    # 1. ヤコビアン O_k(x) の計算のためのラッパー関数
    function eval_log_psi_real(p)
        # log_psi の評価 (バッチ全体)
        out = eval_complex_network_real(model, states, p, st)
        # 複素NQSの場合は、ここで実部と虚部を合成した複素数ベクトルを返す
        return out
    end

    function eval_log_psi_imag(p)
        # log_psi の評価 (バッチ全体)
        out = eval_complex_network_imag(model, states, p, st)
        # 複素NQSの場合は、ここで実部と虚部を合成した複素数ベクトルを返す
        return out
    end

    # Zygoteでヤコビアンを取得 O: [n_walkers, n_params]
    O_real = Zygote.jacobian(eval_log_psi_real, ps_flat)[1] 
    O_imag = Zygote.jacobian(eval_log_psi_imag, ps_flat)[1] 
    O_matrix = O_real .- im .* O_imag # 複素数のヤコビアン行列
    
    # 計算の都合上、転置して [n_params, n_walkers] にする
    O = transpose(O_matrix)

    # 2. 中心化（平均を引いてゆらぎにする）
    O_mean = sum(O, dims=2) ./ n_walkers
    O_centered = O .- O_mean
    E_mean = sum(E_loc) ./ n_walkers
    E_centerd = E_loc .- E_mean


    # 3. S行列とFベクトルの構築
    # O_centered * O_centered' はパラメータ次元の行列になる
    S = real.((conj.(O_centered) * transpose(O_centered)) ./ n_walkers)
    
    # E_centerd は1次元配列なので、O_centeredとの積でベクトルになる
    R = real.((transpose.(O) * E_centerd) ./ n_walkers)


    # 4. 正則化（対角成分を少し底上げして逆行列計算を安定化）
    lambda = max(epsilon2 * decay^epoch, lambda_min) 
    S_reg = S + epsilon * I + lambda * Diagonal(S)

    # 5. 連立方程式 S * Δp = R を解く
    delta_p = S_reg \ R

    return delta_p
end

"""
minSR 勾配計算用の局所エネルギー外れ値クリッピング（ロバストな MAD 基準）。
実部・虚部それぞれ中央値 ± (mad_factor * 1.4826 * MAD) に収める（mad_factor <= 0 で無効）。
※ 期待値 <E>・VarE のログ出力には生の E_loc を使い、勾配の向きを乱す極端なノード近傍外れ値だけを抑える。
"""
function clip_local_energy(E_lst::AbstractVector{ComplexF32}, mad_factor::Real)
    mad_factor <= 0 && return E_lst
    E_cpu = Array(E_lst)
    re = real.(E_cpu)
    im_ = imag.(E_cpu)

    med_re = median(re)
    mad_re = median(abs.(re .- med_re))
    if mad_re > 0f0
        half_re = Float32(mad_factor * 1.4826) * mad_re
        re = clamp.(re, med_re - half_re, med_re + half_re)
    end

    med_im = median(im_)
    mad_im = median(abs.(im_ .- med_im))
    if mad_im > 0f0
        half_im = Float32(mad_factor * 1.4826) * mad_im
        im_ = clamp.(im_, med_im - half_im, med_im + half_im)
    end

    return copyto!(similar(E_lst), ComplexF32.(re, im_))
end

"""
MinSR / SPRING 更新方向 δθ (θ ← θ - η δθ)
- spring_mu == 0（既定）または prev_delta === nothing のときは通常の MinSR:
    δθ = O' (O O' + λ I)^{-1} E
- spring_mu > 0 かつ prev_delta が与えられたときは SPRING (Goldshlager et al., J. Comput. Phys. 2024):
    φ  = μ δθ_prev
    δθ = φ + O' (O O' + λ I)^{-1} (E - O φ)
  計算コスト増は O*φ の行列ベクトル積1回のみで、過去バッチの曲率情報を慣性的に引き継ぐ。
T = O * O' の連立方程式は Float64 で解き、小 λ での桁落ち・数値不安定を防ぐ。
戻り値の要素型は E と同じ（実数 O_r, E_r に対して Float32）にする。
"""
function minSR_update(O::AbstractMatrix, E::AbstractVector, epoch, epsilon, decay, lambda_min;
                      prev_delta::Union{Nothing, AbstractVector} = nothing,
                      spring_mu::Real = 0.0f0)
    use_spring = (prev_delta !== nothing) && (spring_mu > 0)
    if use_spring
        mu = eltype(E)(spring_mu)
        phi = mu .* prev_delta
        E_eff = E .- (O * phi)
    else
        E_eff = E
    end

    T = Float64.(Array(O * O'))
    R = Float64.(Array(E_eff))
    lambda = Float64(max(epsilon * decay^epoch, lambda_min))
    for i in axes(T, 1)
        T[i, i] += lambda
    end
    F = cholesky(Symmetric(T); check = false)
    x = issuccess(F) ? (F \ R) : (Symmetric(T) \ R)
    xd = copyto!(similar(E, eltype(E), length(x)), eltype(E).(x))

    if use_spring
        return phi .+ (O' * xd)
    else
        return O' * xd
    end
end

function SR_update(O::AbstractMatrix, E::AbstractVector, epoch, epsilon, decay, lambda_min)
    S = Array(O' * O)
    R = Array(O' * E)
    lambda = max(epsilon * decay^epoch, lambda_min) 
    x = (S + lambda .* I) \ R
    xd = copyto!(similar(E, Float32, length(x)), x)
 
    return xd
end


end # module Optimise
