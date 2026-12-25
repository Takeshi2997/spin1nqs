module Sampler

using CUDA
using Random
using Lux
using ..Hilbert
using ..Model

export MCMCSampler, sample_step!, sample_step_uniform!, scheduled_beta

"""
エポックに応じた重点サンプリング温度パラメータ β(epoch) を返す。
- beta_end < 0（未指定）のときは常に beta_start を返す（従来互換）。
- 0 <= beta_end のときは epoch = 1 で beta_start、epoch = n_epochs で beta_end へ線形減衰する。
"""
function scheduled_beta(epoch::Integer, n_epochs::Integer, beta_start::Real, beta_end::Real = -1.0f0)
    b0 = Float32(beta_start)
    b1 = Float32(beta_end)
    b1 < 0.0f0 && return b0
    n_epochs <= 1 && return b1
    frac = clamp(Float32(epoch - 1) / Float32(n_epochs - 1), 0.0f0, 1.0f0)
    return b0 + (b1 - b0) * frac
end

"""
MCMCの作業用メモリを管理する構造体
"""
struct MCMCSampler
    proposed_states::CuArray{Float32, 3}      # 提案状態を入れるバッファ
    accepted::CuArray{Int32, 1}             # 受理率
    h_factor::CuArray{Float32, 1}           # ヘイスティングス因子
    current_inputs::CuArray{Float32, 3}       # NN入力用(現在)
    proposed_inputs::CuArray{Float32, 3}      # NN入力用(提案)
    rand_vals::CuArray{Float32, 1}          # 受容判定用の一様乱数バッファ
    proposal_rand::CuArray{Float32, 2}      # 提案カーネル用の乱数バッファ [4, n_walkers]
    proposal_tmp::CuArray{Int32, 3}         # 提案カーネル用の作業配列 [n_modes, 3, n_walkers]

    function MCMCSampler(basis)
        # ウォーカー数分のメモリを初期化時に「一度だけ」確保する
        proposed_states = CUDA.zeros(Float32, size(basis.states))
        accepted = CUDA.zeros(Int32, basis.n_walkers)
        h_factor = CUDA.ones(Float32, basis.n_walkers)
        current_inputs = CUDA.zeros(Float32, size(basis.states))
        proposed_inputs = CUDA.zeros(Float32, size(basis.states))
        rand_vals = CUDA.zeros(Float32, basis.n_walkers)
        proposal_rand = CUDA.zeros(Float32, 4, basis.n_walkers)
        proposal_tmp = CUDA.zeros(Int32, size(basis.states))
        new(proposed_states, accepted, h_factor, current_inputs, proposed_inputs,
            rand_vals, proposal_rand, proposal_tmp)
    end
end

"""
全ウォーカーを並列に1ステップ進める関数
"""
function sample_step!(sampler::MCMCSampler, basis, model, kmax, n_particle, ps, st, beta)
    # 1. 提案状態の生成
    # basis.states に2体散乱を適用し、結果を sampler.proposed_states に書き込む
    Hilbert.generate_proposal!(basis.states, sampler.proposed_states, sampler.h_factor,
                               sampler.proposal_rand, sampler.proposal_tmp,
                               kmax, n_particle, basis.threads)
    
    # 2. 波動関数の評価 (Model.jl)
    # NNに入力するため Int32 -> Float32 へ型変換してバッファへコピー
    sampler.current_inputs .= basis.states
    sampler.proposed_inputs .= sampler.proposed_states

    # 現在の状態 x と提案状態 x' の log|Ψ| を計算
    # 出力は [2, n_walkers] の行列
    log_psi_current_real = eval_complex_network_real(model, sampler.current_inputs, ps, st)
    log_psi_proposed_real = eval_complex_network_real(model, sampler.proposed_inputs, ps, st)

    # 3. メトロポリス判定の準備
    rand!(sampler.rand_vals) # [0, 1) の乱数を生成
   
    # 4. 並列受容・棄却判定
    blocks = ceil(Int, basis.n_walkers / basis.threads)
    @cuda threads=basis.threads blocks=blocks _accept_reject_kernel!(
        basis.states, sampler.proposed_states, sampler.h_factor,
        log_psi_current_real, log_psi_proposed_real,
        sampler.rand_vals, basis.n_modes, beta
    )

    return nothing
end

"""
全ウォーカーを並列に1ステップ進める関数
"""
function sample_step_uniform!(sampler::MCMCSampler, basis, model, kmax, n_particle, ps, st, beta)
    
    # 1. 提案状態の生成
    # basis.states に2体散乱を適用し、結果を sampler.proposed_states に書き込む
    Hilbert.generate_proposal!(basis.states, sampler.proposed_states, sampler.h_factor,
                               sampler.proposal_rand, sampler.proposal_tmp,
                               kmax, n_particle, basis.threads)
    
    # 2. 波動関数の評価 (一様ターゲット ψ = const)
    log_psi_current_real = CUDA.zeros(Float32, basis.n_walkers)
    log_psi_proposed_real = CUDA.zeros(Float32, basis.n_walkers)

    # 3. メトロポリス判定の準備
    rand!(sampler.rand_vals) # [0, 1) の乱数を生成
   
    # 4. 並列受容・棄却判定
    blocks = ceil(Int, basis.n_walkers / basis.threads)
    @cuda threads=basis.threads blocks=blocks _accept_reject_kernel!(
        basis.states, sampler.proposed_states, sampler.h_factor,
        log_psi_current_real, log_psi_proposed_real,
        sampler.rand_vals, basis.n_modes, beta
    )

    return nothing
end

"""
各ウォーカーごとにメトロポリス判定を行い、受容なら状態を更新するカーネル
"""
function _accept_reject_kernel!(states, proposed_states, h_factor, log_psi_cur_real, log_psi_prop_real, rand_vals, n_modes, beta)
    # 自分が担当するウォーカー(列)のインデックス
    w = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if w <= size(states, 3)
        # 受容確率: P(x -> x') = |Ψ(x') / Ψ(x)|^2
        log_P = (2 - beta)* (log_psi_prop_real[w] - log_psi_cur_real[w])
        
        # log(乱数) < log(P) ならば受容
        if log(rand_vals[w]) < log_P + log(h_factor[w])
            # 受容: proposed_states の内容を states に上書きコピー
            for m in 1:n_modes
                for s in 1:3
                    states[m, s, w] = proposed_states[m, s, w]
                end
            end
        end
    end
    return nothing
end

"""
全ウォーカーを並列に1ステップ進める関数
accepted ratio計算
"""
function sample_step!(sampler::MCMCSampler, basis, n_accepted, model, kmax, n_particle, ps, st, beta)
    
    # 1. 提案状態の生成
    # basis.states に2体散乱を適用し、結果を sampler.proposed_states に書き込む
    Hilbert.generate_proposal!(basis.states, sampler.proposed_states, sampler.h_factor,
                               sampler.proposal_rand, sampler.proposal_tmp,
                               kmax, n_particle, basis.threads)
    
    # 2. 波動関数の評価 (Model.jl)
    # NNに入力するため Int32 -> Float32 へ型変換してバッファへコピー
    sampler.current_inputs .= basis.states
    sampler.proposed_inputs .= sampler.proposed_states

    # 現在の状態 x と提案状態 x' の log|Ψ| を計算
    # 出力は [2, n_walkers] の行列
    log_psi_current_real = eval_complex_network_real(model, sampler.current_inputs, ps, st)
    log_psi_proposed_real = eval_complex_network_real(model, sampler.proposed_inputs, ps, st)

    # 3. メトロポリス判定の準備
    rand!(sampler.rand_vals) # [0, 1) の乱数を生成
   
    # 4. 並列受容・棄却判定
    blocks = ceil(Int, basis.n_walkers / basis.threads)
    @cuda threads=basis.threads blocks=blocks _accept_reject_kernel!(
        basis.states, sampler.proposed_states, n_accepted, sampler.h_factor,
        log_psi_current_real, log_psi_proposed_real,
        sampler.rand_vals, basis.n_modes, beta
    )

    return nothing
end

"""
各ウォーカーごとにメトロポリス判定を行い、受容なら状態を更新するカーネル
accepted ratio計算
"""
function _accept_reject_kernel!(states, proposed_states, n_accepted, h_factor, log_psi_cur_real, log_psi_prop_real, rand_vals, n_modes, beta)
    # 自分が担当するウォーカー(列)のインデックス
    w = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    
    if w <= size(states, 3)
        # 受容確率: P(x -> x') = |Ψ(x') / Ψ(x)|^2
        log_P = (2 - beta)* (log_psi_prop_real[w] - log_psi_cur_real[w])
        
        # log(乱数) < log(P) ならば受容
        if log(rand_vals[w]) < log_P + log(h_factor[w])
            # 受容: proposed_states の内容を states に上書きコピー
            for m in 1:n_modes
                for s in 1:3
                    states[m, s, w] = proposed_states[m, s, w]
                end
            end
            n_accepted[w] = 1
        end
    end
    return nothing
end

end # module Sampler