module Hilbert

using CUDA
using Random

export MomentumSpinorBasis, initialize_states!, generate_proposal!

"""
波数(運動量)表示・スピン f=1 のボゾン多体系ヒルベルト空間
"""
mutable struct MomentumSpinorBasis
    k_max::Int          # カットオフ波数
    n_modes::Int        # モード総数 (2 * k_max + 1)
    n_particles::Int    # 全粒子数 (N)
    n_walkers::Int      # 並列ウォーカー数 (バッチサイズ)
    threads::Int
    
    # 状態配列: サイズ [n_modes, スピン成分数(3), n_walkers]
    # モードインデックス: 1 => -k_max, ..., (k_max+1) => 0, ..., n_modes => +k_max
    # スピン成分インデックス: 1 => m=-1, 2 => m=0, 3 => m=+1
    states::CuArray{Float32, 3} 

    function MomentumSpinorBasis(k_max::Int, n_particles::Int, threads::Int, n_walkers::Int)
        n_modes = 2 * k_max + 1
        states = CUDA.zeros(Float32, n_modes, 3, n_walkers)
        new(k_max, n_modes, n_particles, n_walkers, threads, states)
    end
end

"""
指定された全粒子数 N・総磁化 M_z・総運動量 P（整数角運動量）を満たす初期状態を生成する
- basis: MomentumSpinorBasis のインスタンス
- target_Mz: 目標とする総磁化 M_z の値 (例: 0, -N, +N など)
- target_P: 目標とする総運動量 P = Σ l * n_{l,s} の値 (既定: 0。回転子励起なら 1)
"""
function initialize_states!(basis::MomentumSpinorBasis, target_Mz::Int, target_P::Int = 0)
    N = basis.n_particles
    L = basis.n_modes
    zero = div(L - 1, 2) + 1
    
    # 物理的要件のチェック
    if abs(target_Mz) > N * 1
        error("総磁化 M_z の絶対値は全磁化 N * 1 を超えることはできません。")
    end
    if abs(target_P) > N * basis.k_max
        error("総運動量 P の絶対値 ($(abs(target_P))) は N * k_max ($(N * basis.k_max)) を超えることはできません。")
    end
    
    # CPU上で初期状態のベース (L × 3行列) を作成（まず全粒子を l = 0 に配置）
    base_state = zeros(Int32, L, 3)
    base_state[zero, 2] = N - abs(target_Mz)   # sz = 0
    if target_Mz >= 0
        base_state[zero, 3] = target_Mz         # sz = +1
    else
        base_state[zero, 1] = -target_Mz        # sz = -1 (負のMzで負の占有数を書かない)
    end

    # target_P ≠ 0 の場合、スピンを変えずに粒子を l = 0 から l = ±dl へ移して総運動量を合わせる
    if target_P != 0
        rem = target_P
        dir = sign(target_P)
        for s in (2, 3, 1)
            while rem != 0 && base_state[zero, s] > 0
                dl = min(abs(rem), basis.k_max) * dir
                base_state[zero, s] -= Int32(1)
                base_state[zero + dl, s] += Int32(1)
                rem -= dl
            end
            rem == 0 && break
        end
        @assert rem == 0 "target_P=$target_P の初期状態構築に失敗しました (rem=$rem)"
    end

    # 保存量の健全性チェック
    @assert sum(base_state) == N
    @assert sum((s - 2) * base_state[m, s] for m in 1:L, s in 1:3) == target_Mz
    @assert sum((m - zero) * base_state[m, s] for m in 1:L, s in 1:3) == target_P

    # 作成したベース状態を、全ウォーカー(バッチ)分コピーして3次元配列にする
    # repmatのような操作を行い、CPU上で [L, 3, n_walkers] の配列を作る
    initial_states_cpu = repeat(base_state, 1, 1, basis.n_walkers)
    
    # 最後にGPU (CUDA) へ一括転送して構造体の状態を上書き
    copyto!(basis.states, CuArray(initial_states_cpu))
    
    return nothing
end

"""
全ウォーカーに対して、ランダムな2体散乱を提案する関数（事前確保バッファ再利用版）
"""
function generate_proposal!(
    states::CuArray{Float32, 3},
    proposed_states::CuArray{Float32, 3},
    h_factor::CuArray{Float32, 1},
    rand_vals::CuArray{Float32, 2},
    tmp_states::CuArray{Int32, 3},
    k_max::Int, n_particles::Int, threads::Int
)
    n_walkers = size(states, 3)
    rand!(rand_vals)
    blocks = ceil(Int, n_walkers / threads)
    @cuda threads=threads blocks=blocks _proposal_kernel!(
        states, proposed_states, tmp_states, h_factor, rand_vals, k_max, n_particles
    )
    return nothing
end

"""
全ウォーカーに対して、ランダムな2体散乱を提案する関数（後方互換ラッパー）
- states: 現在の状態配列 [n_modes, 3, n_walkers]
- proposed_states: 提案状態を書き込むための配列（同じサイズ）
- k_max: カットオフ波数
"""
function generate_proposal!(states::CuArray{Float32, 3}, proposed_states::CuArray{Float32, 3}, h_factor::CuArray{Float32, 1},
    k_max::Int, n_particles::Int, threads::Int)
    n_walkers = size(states, 3)
    rand_vals = CUDA.zeros(Float32, 4, n_walkers)
    tmp_states = CUDA.zeros(Int32, 2 * k_max + 1, 3, n_walkers)
    return generate_proposal!(states, proposed_states, h_factor, rand_vals, tmp_states, k_max, n_particles, threads)
end

"""
各ウォーカーごとに独立して1つのランダムな2体散乱を提案するカーネル
"""
function _proposal_kernel!(states, proposed_states, tmp_states, h_factor, rand_vals, k_max, n_particles)
    # ウォーカーのインデックスを指定
    w = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    n_modes = 2 * k_max + 1
    
    if w <= size(states, 3)

        # 1. 状態のコピー
        for m in 1:n_modes, s in 1:3
            proposed_states[m, s, w] = states[m, s, w]
            tmp_states[m, s, w] = states[m, s, w]
        end

        # 2. ターゲットの波数・スピンを選択            
        m1, s1 = k_max + 1, 2
        # CUDA.rand (cuRAND) は区間 (0,1] で 1.0f0 を含むため、target が
        # n_particles を超えると選択ループがフォールスルーして状態が壊れる。クランプで防ぐ。
        target = min(trunc(Int32, rand_vals[1, w] * n_particles) + 1, n_particles)
        count = Int32(0)
        for m in 1:n_modes, s in 1:3
            occ = tmp_states[m, s, w]
            if occ > 0
                prev_count = count
                count += occ
                if prev_count < target <= count; m1 = m; s1 = s; break; end
            end
        end
        tmp_states[m1, s1, w] -= 1
        
        m2, s2 = k_max + 1, 2
        target = min(trunc(Int32, rand_vals[2, w] * (n_particles - 1)) + 1, n_particles - 1)
        count = Int32(0)
        for m in 1:n_modes, s in 1:3
            occ = tmp_states[m, s, w]
            if occ > 0
                prev_count = count
                count += occ
                if prev_count < target <= count; m2 = m; s2 = s; break; end
            end
        end
        tmp_states[m2, s2, w] -= 1
        
        # 3. スピンの交換
        s1_new, s2_new = s1, s2
        rand_val = rand_vals[3, w]
        if (s1 == 2 && s2 == 2) && rand_val < 0.9f0
            s1_new, s2_new = 1, 3
        elseif (s1 == 1 && s2 == 3) && rand_val < 0.9f0
            s1_new, s2_new = 2, 2
        elseif (s1 == 3 && s2 == 1) && rand_val < 0.9f0
            s1_new, s2_new = 2, 2
        else
            s1_new, s2_new = s1, s2
        end

        # 4. 散乱後の波数を計算
        # ハミルトニアンと整合する全範囲 q ∈ [-2k_max, +2k_max] から対称・一様に選択する。
        # これにより同スピン異運動量の 2 通り q 縮退が常に範囲内に収まり詳細釣り合いが厳密に成り立つ。
        # cuRAND の r == 1.0f0 端点もクランプで防ぐ。
        r = rand_vals[4, w]
        n_q = 4 * k_max + 1
        q = min(trunc(Int32, r * n_q), Int32(n_q - 1)) - Int32(2 * k_max)
        k1 = m1 - k_max - 1
        k2 = m2 - k_max - 1
        k1_new = k1 + q
        k2_new = k2 - q
        m1_new = k1_new + k_max + 1
        m2_new = k2_new + k_max + 1

        if m1_new < 1 || m2_new < 1 || m1_new > n_modes || m2_new > n_modes
            h_factor[w] = 1f0
            return
        end
        
        # 5. 移動先の粒子を増やす
        proposed_states[m1, s1, w] -= 1
        proposed_states[m2, s2, w] -= 1
        proposed_states[m1_new, s1_new, w] += 1
        proposed_states[m2_new, s2_new, w] += 1

        # 6. Hastings因子の計算
        factor = 1f0
        if s1 == s2 && m1 == m2
            factor /= states[m1, s1, w] * (states[m2, s2, w] - 1)
        else
            factor /= states[m1, s1, w] * states[m2, s2, w] * 2
        end

        if s1_new == s2_new && m1_new == m2_new
            factor *= proposed_states[m1_new, s1_new, w] * (proposed_states[m2_new, s2_new, w] - 1)
        else
            factor *= proposed_states[m1_new, s1_new, w] * proposed_states[m2_new, s2_new, w] * 2
        end

        # ---- 追加: q の縮退度補正 ----
        # 順方向: 行き先が同スピン・異運動量なら同じ終状態を与える q が2通り
        if s1_new == s2_new && m1_new != m2_new
            factor /= 2f0
        end
        # 逆方向: 元の2軌道が同スピン・異運動量なら逆過程の q が2通り
        if s1 == s2 && m1 != m2
            factor *= 2f0
        end
 
        h_factor[w] = factor
    end

    return nothing
end

end # module Hilbert