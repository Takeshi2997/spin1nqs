（2026-12-24 作成：大 $N$ 領域 $L = 2\pi, U_0 = 8.0$ に向けた NQS コードの事前準備・バグ修正・ベンチマーク診断・アーキテクチャ改善の記録）

関連ノート：[[今後の計算計画]] / [[計算結果まとめ_ED]] / [[パラメータと物理量の定義]] / [[運動量切断と接触相互作用のくりこみ]] / [[サポート不一致について]]

---

## 1. 概要

段階 4（$N \ge 10$ での $r_c(N) \to r^* \approx 0.42$ 検証）に向け、NQS コード一式（`src/`, `posts/`, `params/`, `tests/`）に対して以下を実施した。

1. **ED と同一規約への統一**：2 体くりこみ、固定周長 $L = 2\pi$、総運動量セクター `target_P`（$P = 0, 1$）、秩序変数 $m_1^2$ 等のポスト処理出力を導入。
2. **重大バグ 3 件＋数値安定性・高速化 7 件の修正**：MCMC 詳細釣り合い、Jastrow ヤコビアン、`post.jl` リウェイティング、`minSR` 精度等を修正。
3. **強結合ベンチマーク（$N = 8, k_{\max} = 6, U_0 = 8.0, r = 0.35$）による符号構造の壁の特定と解消**：
   - 反強磁性一重項の **Marshall 符号 $(-1)^{N_+}$** を導入
   - 五重項斥力 $u_2 > 0$ に由来する非 Marshall ノード（符号反転）に対応するため **マルチヘッド複素 Log-Sum-Exp 出力（`n_heads = 4`）** を実装

---

## 2. ED 規約との統一（くりこみ・固定 $L$・`target_P`・ポスト処理）

- **2 体くりこみモジュール新設**：`src/renorm.jl`
  - `exacts/ed_scan.jl` と完全同一の環上 2 粒子くりこみ（`ring_two_body_energy`, `bare_coupling`, `dbare_du`, `renormalize`）を `Float64` で実装。
  - `resolve_system_params(sys_config)` で以下を統一解決し、`main.jl` / `main_chain.jl` / `posts/post.jl` で共通利用：
    - `L_box`（数値または `"2pi"`）→ `L_per_N` → 未指定時は旧規約 $N \cdot (2\pi/4)$（後方互換）。
    - `u0` & `ratio`（$c_1 = U_0/(2-r),\ c_0 = r c_1$）または直接 `(c0, c1)`。
    - `renorm = true/false`（未指定時は `false` で旧設定と互換）。
    - `target_P`（総運動量セクター、既定 `0`）。
  - 実行時に保存する `config.toml` の `[resolved]` セクションに `c0b, c1b, u0b, u2b, du0b, du2b, E2_ring` 等を記録。
- **総運動量セクター `target_P` 対応**：`src/hilbert.jl`
  - `initialize_states!(basis, target_Mz, target_P = 0)` に拡張。$P \neq 0$ ではスピンを保ったまま粒子を $l = 0$ から $l = \pm \Delta l$ へ移動し、$N, M_z, P$ をアサート検証。MCMC の 2 体散乱提案は総運動量を厳密保存するため、そのまま $P$ セクターに留まる。
- **CLI と設定テンプレート整備**：`src/main_chain.jl`, `params/config_u8_ring.toml`, `Makefile`
  - `src/main_chain.jl` に `--c0`, `--u0`, `--ratio`, `--L_box`, `--renorm`, `--target_P`, `--outdir`, `--lr`, `--lr_decay`, `--lr_min`, `--clip`, `--lambda_min`, `--marshall_sign`, `--n_heads` を追加（未指定時は `config.toml` を継承）。
  - $L = 2\pi, U_0 = 8.0$ 用の標準設定 `params/config_u8_ring.toml` を新設。
- **ポスト処理拡張**：`posts/post.jl`, `Makefile`
  - `julia --project posts/post.jl <学習dir> <epoch> [出力dir]`（または `make post SRC=... EPOCH=...`）で実行可能にし、チェックポイントのパラメータ数を自動検出。
  - `eval_space_correlation` に ED（`density_summary`）と同一定義の `grho0`, `grhoL2`, `x_half`, `x_grho1`, `m1`, `m1_sq`（$m_1^2$）, `m2`, `m2_sq` と `dE`, `dE_per_dimer` を追加し `log_epoch<N>.txt` へ出力。

---

## 3. 発見・修正したバグと最適化一覧

### 重大なバグ（計算結果の正しさに直結）

| # | 箇所 | 問題点 | 修正内容 |
|---|---|---|---|
| 1 | `src/hilbert.jl` (`_proposal_kernel!`) | `q = floor(Int, r * n_modes) - k_max - 1` により $q \in [-k_{\max}-1, k_{\max}-1]$ と非対称かつ幅が半分で、$|m_1' - m_2| > k_{\max}$ で 2 通り縮退補正の前提が破れ**詳細釣り合いが崩壊**していた | $q \in [-2k_{\max}, +2k_{\max}]$（幅 $4k_{\max}+1$）から cuRAND `1.0f0` クランプ付きで対称・一様生成に変更 |
| 2 | `src/model.jl` (`eval_complex_network`) | `scaled_input` と `jastrow_logpsi` で $s = N/3$ を **2 回割っており**（$s^{-4}$）、$s^{-2}$ 規約の `jastrow_O` と $(N/3)^2$ 倍（$N=12$ で 16 倍）ずれていた | 二重割り算を解消し、順伝播と `jastrow_O` を $s^{-2}$ 規約で厳密一致 |
| 3 | `posts/post.jl`, `src/blur.jl` | $\beta = 0.7$ で $|\psi|^{2-\beta}$ からサンプルしているのに `logw = beta * real(log_psi)` がコメントアウトされ、`q = 0` の `blur` が `logw = 0` を返していたため誤った分布で期待値を評価していた | `q == 0` 時は直接 `beta * real(log_psi)` でリウェイティング、`q > 0` 時も `blur(..., beta=beta)` を一般の $\beta$ に厳密対応 |

### 数値安定性・クラッシュ防止・高速化

| # | 箇所 | 内容 |
|---|---|---|
| 4 | `src/optimise.jl` (`minSR_update`) | `T = O * O'` の連立方程式を `Float64` の対称正定値 Cholesky（フォールバック付き）で解き、返却型を `ComplexF32` → `eltype(E)`（`Float32`）に修正（`InexactError` 防止・小 $\lambda$ 安定化） |
| 5 | `src/main.jl`, `src/main_chain.jl` | 勾配クリッピング係数を `1.0f0 / gnorm` → `clipping_threshold / gnorm` に修正（不連続ジャンプ解消）。`E_lst .- ComplexF32(E_mean)` へ変更。指数学習率減衰 `lr_decay` / `lr_min` と `gnorm_max` ログを追加 |
| 6 | `src/physics.jl` | `_scattering_kernel!` の `counts[w]` オフバイワン（`transition_idx - 1`）と上限アサート追加。`compute_local_S2` / `_s2_kernel!` を現状態初期化＋`1:c` スライスに変更し `0 * Inf = NaN` を防止・高速化 |
| 7 | `posts/post.jl` | `PhysicsBuffer` 上限を `2k_max+1` → `4k_max+1` に修正。相関計算にチャンク計算済み `all_outputs` を再利用して OOM を防止 |
| 8 | `src/main.jl`, `src/main_chain.jl` | 未使用の `blurred_proposed_states` 確保を削除（$N=16, k_{\max}=6$ で約 0.8 GB 削減）。`compute_local_S2` を `log_iter` エポックのみに限定。`logw_lst, E_lst, O_lst` をループ外へ事前確保 |
| 9 | `src/hilbert.jl`, `src/sampler.jl` | `proposal_rand`, `proposal_tmp` を `MCMCSampler` に事前確保して毎ステップの `cudaMalloc` を解消（`sample_step_uniform!` の配列サイズバグも修正） |

---

## 4. 強結合ベンチマーク診断と符号構造への対応

対象点：**$N = 8, k_{\max} = 6, U_0 = 8.0, L = 2\pi, r = 0.35, P = 0$**  
ED 厳密参照値（`data_server/results/u8.0_L6.283185307179586/N8_k6_r0.35.csv`）：
- $c_{0b} = 0.470185,\ c_{1b} = 5.171595$（$u_{0b} = -9.8730,\ u_{2b} = +5.6418$）
- $E_0 = -33.1869$（$4 E_2 = -32.0004,\ \Delta E = -1.1865$）、$E_{K=1} = -32.6638$（$dE_{K=1} = 0.5231$）
- $g_\rho(0) = 2.1316,\ g_\rho(L/2) = 0.6239,\ x_{\rm half} = 1.0619,\ m_1^2 = 0.3413,\ m_2^2 = 0.2083$

### 段階的な改善の推移

1. **初期構成（`n_heads = 1`, `marshall_sign = false`）**
   - `lr = 0.01` 固定・`lr_decay` ありのどちらでも **`Re<E> ≈ -29.1〜-29.2`、`Re<S2> ≈ 0.7〜1.0`、`VarE ≈ 30〜87`、`gnorm_max ≈ 90〜200`** で完全頭打ち（4 自由ダイマー `-32.00` より高い）。
   - 原因：強結合（`n_off ≈ 4.5`）では粒子が全 13 モードに広がり、`log(1+n)` 入力の浅い MLP では反強磁性一重項の Marshall 符号 $(-1)^{N_+}$ を全モードにわたって表現し切れない。
2. **Marshall 符号導入（`marshall_sign = true`, `lambda_min = 0.01`）**
   - $\log\psi \leftarrow \log\psi + i\pi \sum_l n_{l,+1}$ を組み込むと、**Epoch 300 時点で一気に壁を突破**：
     - `Re<E>`: `-29.2` → **`-32.16`**（Epoch 1000〜2600 で横ばい）
     - `Re<S2>`: `0.70` → **`0.00〜0.06`**（完全なスピン一重項を達成）
     - `VarE`: `65` → **`2.4〜4.5`**、`n_clipping` も `0〜3` へ激減
     - `post.jl`（Epoch 1000）：$m_1^2 = 0.329$（ED `0.341` と 3.6% 以内）、一方 $g_\rho(0) = 2.473$（ED `2.132` より高）、$x_{\rm half} = 0.534$（ED `1.062` の半分）、$\Delta E = -0.141$（ED `-1.186` に対し `+1.045` 不足）。
3. **ED 符号構造の直接診断（`tests/check_ed_signs.jl`）**
   - まず `r = 0.35`（$c_0 \neq 0$）でのカーネル一致を確認：$\max\lvert H_{\rm kernel} - H_{\rm exact}\rvert = 2.18 \times 10^{-6}$、エルミート誤差 `0.000`（ハミルトニアンは完全一致）。
   - ED 基底状態から Marshall 符号を除いた後の「非 Marshall 負符号成分」の重みと、符号を正に固定したときのエネルギー損失を測定：

| 系 | $r$ | ED $E_0$ | $E$（Marshall 正固定） | 差（損失） | 非 Marshall 負重み |
|---|---:|---:|---:|---:|---:|
| $N=4, k_{\max}=6$ | `0.00` | $-18.555$ | $-18.440$ | $+0.115$ | `0.045%` |
| $N=4, k_{\max}=6$ | `0.35` | $-16.232$ | $-15.402$ | **`+0.829`** | `0.714%` |
| $N=4, k_{\max}=6$ | `1.00` | $-15.639$ | $-4.097$ | **`+11.542`** | **`21.23%`** |
| $N=6, k_{\max}=4$ | `0.00` | $-33.954$ | $-33.940$ | $+0.014$ | `0.006%` |
| $N=6, k_{\max}=4$ | `0.35` | $-25.618$ | $-24.988$ | **`+0.630`** | `0.486%` |
| $N=6, k_{\max}=4$ | `1.00` | $-22.285$ | $+4.206$ | **`+26.490`** | **`32.34%`** |

   - **結論**：残り `+1.045` の差と $g_\rho(0)$ 過大評価の正体は、五重項斥力 $u_2 > 0$ が実空間の接触相関ホール（$g_2(0) \to 0$）を掘る際に運動量空間に生じる **非 Marshall 符号反転（ノード $\psi = 0$）** である。1 ヘッドの $\psi = e^{u+iv}$ はノードで $u \to -\infty$ 特異点を持つため学習できなかった。
4. **マルチヘッド複素 Log-Sum-Exp 出力の実装（`n_heads = 4`）**
   - `src/model.jl` の最終層を `Dense(hidden_dim => 2 * n_heads)` に拡張し、
     $$\log\psi_{\rm NQS}(x) = \log\!\left(\sum_{c=1}^{C} e^{u_c(x) + i v_c(x)}\right)$$
     を構成（初期バイアスはヘッド 1 を位相 $0$・振幅 $0$、ヘッド 2 を位相 $\pi$・振幅 $-2$ 等に配置）。
   - `src/jacobian.jl` の `compute_O_bar` を複素 softmax 重み $w_c = e^{z_c}/\sum_j e^{z_j}$ を用いた閉形式 GPU ヤコビアンへ拡張（`n_heads = 1, 2, 4` すべてで Zygote と一致確認済み）。
   - `params/config_u8_ring.toml` で `n_heads = 4`, `marshall_sign = true` を標準化（次ステップでサーバーベンチマーク検証予定）。

---

## 5. テストスイートと実行コマンド

- **くりこみ単体テスト（CPU）**：`julia --project tests/test_renorm.jl`（通過確認済み ✓）
- **NQS 修正・ヤコビアン・詳細釣り合い回帰テスト（CPU + GPU）**：`julia --project tests/test_nqs_fixes.jl`（通過確認済み ✓）
  - Jastrow スケーリング & 数値微分一致、`marshall_sign`、$n_{\rm heads} = 1, 2, 4$ の `compute_O_bar` vs Zygote、`minSR` Float64 精度、`target_P` 保存則、$N=4, k_{\max}=1$ 全 23 状態の詳細釣り合い、`compute_local_S2` 有限値性。
- **ED とのカーネル一致・符号構造診断**：`julia --project tests/check_ed_signs.jl`

### 運用上の注意
- **旧 Jastrow チェックポイントとの非互換**：Jastrow 二重スケーリング修正により、2026-12-24 以前のチェックポイントとはスケールが $(N/3)^2$ 異なるため、新条件は `--init fresh` から開始する。
- **負の `ratio` を CLI で渡すとき**：`--ratio=-1.0` のように `=` を使う。
- **VRAM 安定化**：`JULIA_CUDA_MEMORY_POOL=none` を設定して実行する。
