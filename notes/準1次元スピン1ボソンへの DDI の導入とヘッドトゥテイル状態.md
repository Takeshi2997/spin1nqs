
作成：2026-11-08
目的：1次元・運動量基底の ED／NQS に双極子相互作用（DDI）を入れる方法、ヘッドトゥテイル状態の表し方、実験上の注意、先行研究を整理する。

**前提（指導教員との確認事項）**
- 巨大磁気モーメントの系（Dy, Er, Cr など）も想定する → $d/c_1=O(1)$ の相図を扱ってよい。スピン1は最小模型として位置づける。
- リングの曲率は考えず、単なる周期境界（鎖方向 $\hat z$ に固定）でよい。
- 未決定：二次ゼーマン $q_Z$ を入れるか（コードでは引数、既定値 0）。

---

## 1. DDI を1次元・運動量空間に入れる方法

### 1.1 3次元のスピノール DDI

$$
\hat H_{dd}=\frac{c_{dd}}{2}\int d^3r\,d^3r'\;Q_{ij}(\mathbf r-\mathbf r')\,
\hat\psi^\dagger_a(\mathbf r)\hat\psi^\dagger_b(\mathbf r')(F_i)_{ac}(F_j)_{bd}\hat\psi_d(\mathbf r')\hat\psi_c(\mathbf r),
\qquad Q_{ij}(\mathbf r)=\frac{\delta_{ij}-3\hat r_i\hat r_j}{r^3}
$$

- 磁気双極子：$c_{dd}=\mu_0(g_F\mu_B)^2/4\pi=3\hbar^2a_{dd}/M$。
- フーリエ変換：$\tilde Q_{ij}(\mathbf k)=\frac{4\pi}{3}(3\hat k_i\hat k_j-\delta_{ij})$。
- スピノール DDI のこの形は Kawaguchi–Saito–Ueda の一連の研究、Kawaguchi–Ueda のレビュー（Phys. Rep. 520, 253, 2012）で標準。

### 1.2 横方向の積分（単一横モード近似）

鎖方向を $z$、横方向を調和振動子の基底状態に凍結：

$$
\hat\psi_a(\mathbf r)=\phi_0(\rho)\hat\psi_a(z),\qquad |\phi_0|^2=\frac{e^{-\rho^2/l^2}}{\pi l^2}\quad(l：振動子長)
$$

$$
V^{\rm 1D}_{ij}(q)=\int\!\frac{d^2k_\perp}{(2\pi)^2}\,e^{-k_\perp^2l^2/2}\,\tilde Q_{ij}(\mathbf k_\perp,q)
$$

回転対称性より $i\neq j$ は消え、$xx=yy$。必要な積分は

$$
\int\!\frac{d^2k_\perp}{(2\pi)^2}e^{-k_\perp^2l^2/2}=\frac{1}{2\pi l^2},\qquad
\int\!\frac{d^2k_\perp}{(2\pi)^2}e^{-k_\perp^2l^2/2}\frac{q^2}{q^2+k_\perp^2}=\frac{w(u)}{2\pi l^2}
$$

$$
u=\frac{q^2l^2}{2},\qquad w(u)=u\,e^uE_1(u)\qquad(w(0)=0,\ w(\infty)=1)
$$

**結果**

$$
\boxed{\;V_{\rm 1D}(q)=d\,\big[1-3w(u)\big]\,T_{dd},\qquad T_{dd}=\mathbf F_{1\perp}\!\cdot\mathbf F_{2\perp}-2F_{1z}F_{2z}=\mathbf F_1\!\cdot\mathbf F_2-3F_{1z}F_{2z},\qquad d=\frac{c_{dd}}{3l^2}\;}
$$

- $q\to0$：係数 $+d$（鎖方向にそろえる＝ヘッドトゥテイル）。$q\to\infty$：係数 $-2d$（短距離の接触的成分、逆符号）。
- $\mathbf F_\perp\!\cdot\mathbf F_\perp=\frac12(F_+F_-+F_-F_+)$ なので **$M_z$（鎖方向）、$P$、スピン反転 $\mathcal S$ が保存**。全スピン $S$ は保存しない（$SO(3)\to U(1)_z\times\mathbb Z_2$）。
- $\Delta m=\pm1,\pm2$ の項（Einstein–de Haas 過程）は方位角平均で厳密に消える。現実には横励起への双極子緩和として残る（§3.5）。

### 1.3 運動量空間の第二量子化

$$
\hat H_{dd}=\frac{1}{2L}\sum_{k_1,k_2,q}V_{ab\to cd}(q)\,a^\dagger_{k_1+q,c}a^\dagger_{k_2-q,d}a_{k_2,b}a_{k_1,a},\qquad q=\frac{2\pi j}{L}
$$

- 周期的な像 $\sum_nV(x+nL)$ は離散 $q$ で自動的に入る。
- 接触相互作用との違いは係数が $q$ に依存することだけ。運動量基底では長距離相互作用のコストは接触相互作用と同じ（ED・NQS 共通の利点）。

### 1.4 δ関数項と規約（要決定）

$$
V_{\rm 1D}(q)=\underbrace{-2d\,T_{dd}}_{V_\delta:\ \delta(z)\text{ 項}}+\underbrace{3d\,[1-w(u)]\,T_{dd}}_{V_{\rm reg}(q):\ \text{正則な長距離部分}}
$$

偏極原子（$T_{dd}\to-2$）での先行研究との対応：

| 部分 | 対応する先行研究 |
|---|---|
| $V_{\rm reg}$ | Sinha–Santos の $\tilde V_{1d}(k)\propto1-\sigma e^\sigma\Gamma(0,\sigma)$（彼らの $l$ は $\sqrt2$ 倍の定義、$\sigma=u$）。実空間では $e^t\mathrm{erfc}\sqrt t$ を含み、$x=0$ で有限、遠方で $-2c_{dd}/\lvert x\rvert^3$ |
| $V_{\rm reg}$ | Deuretzbacher–Cremon–Reimann の $U_{dd}\tilde V_{dd}(\lvert x\rvert/l_\perp)$。積分値 $4l_\perp U_{dd}=-2c_{dd}/l^2=V_{\rm reg}(0)$ |
| $V_\delta$ | Zdziennicki et al. の式 (11) の $-(4/3)\delta(u)$ 項 |

δ関数項は接触相互作用と区別して測れない（$T_{dd}$ の $\mathbf F\cdot\mathbf F$ 部分は $c_1$ のずれ、$F_zF_z$ 部分は異方的接触項として吸収できる）。

- **規約 A（現行コード）**：$c_0,c_1$ を3次元散乱長 $a_0,a_2$ から決め、$V_\delta$ を別に残す。3次元スピノール双極子の平均場計算で $\tilde Q(\mathbf k)$ をそのまま使うのと同じ。
- **規約 B**：$V_\delta$ を実効接触項に吸収し、$V_{\rm reg}$ だけを DDI とする。

相図の軸の意味が変わるので論文に明記する。コードでは $d$ 単位で `fq = 3*(1 - w) - 2*include_delta`（`include_delta=1` で $1-3w$）。

### 1.5 実装上の注意

- **長距離性の見え方**：$ql\ll1$ では $w\approx u\ln(1/u)$、$V(q)\approx d\,T_{dd}$ はほぼ定数 → 実質的に異方的接触相互作用 $(c_1+d)\mathbf F\cdot\mathbf F-3dF_zF_z$。$1/\lvert x\rvert^3$ は $q^2\ln q$ の補正にのみ現れる。長距離性を示すには $l$ を粒子間隔（$1/n\approx1.6$）に近づける（$l\sim0.5$–$1$）。
- **単一横モード近似の限界**：Zdziennicki et al. によれば $x\lesssim l$ で多モード効果によりポテンシャルが深くなる。Dy, Er では定量的な系統誤差。
- **磁場を傾けた場合**：永年近似で量子化軸を磁場方向にとり直し、全体に $(3\cos^2\theta-1)/2$（Sinha–Santos の $\alpha$）。$\theta=0$ が現設定。
- **階数2のテンソルの帰結**（Wigner–Eckart）
  - $S=0$ の多体状態では1次の寄与が厳密に 0 → 一重項相のエネルギー変化は $O(d^2)$。
  - 二体の五重項：$\lvert M\rvert=2,1,0$ で係数 $-2,+1,+2$（×$d$）。
  - $S=1$ 多重項（奇数系の余った原子）：$E(M)\propto d(3M^2-2)$。$\langle H_{dd}\rangle_{M=1}/\langle H_{dd}\rangle_{M=0}=-1/2$ がコードの検算。
  - 接触では作用しない F=1 の奇チャネル（空間反対称）に長距離 DDI は作用する。

---

## 2. ヘッドトゥテイル状態の表し方

### 2.1 一様なヘッドトゥテイル状態（$M_z=\pm N$）

量子化軸を鎖方向にとっているので、ヘッドトゥテイルは $M_z=N$ セクターにちょうど収まる（軸を鎖に垂直にとると全 $M_z$ の重ね合わせになる）。

$$
|\Psi_{\rm HT}\rangle=\sum_{\{n_k\}}\Phi(\{n_k\})\prod_k\frac{(a^\dagger_{k,+1})^{n_k}}{\sqrt{n_k!}}|0\rangle,\qquad\sum_kn_k=N,\ \ \sum_kk\,n_k=P
$$

$\Phi$ は1成分の双極子 Lieb–Liniger 模型の基底状態：

$$
\hat H_{\rm HT}=\sum_k\varepsilon_ka^\dagger_ka_k+\frac{1}{2L}\sum V_{++}(q)\,a^\dagger_{k_1+q}a^\dagger_{k_2-q}a_{k_2}a_{k_1},\qquad V_{++}(q)=c_0+c_1-2d\,[1-3w(u_q)]
$$

（$\lvert{+}{+}\rangle$ では $\mathbf F_1\cdot\mathbf F_2=1$、$T_{dd}=-2$。）

- 弱結合では $\Phi\approx(a^\dagger_{0,+1})^N\lvert0\rangle/\sqrt{N!}$。
- $\lvert{-}1\rangle^{\otimes N}$ と厳密に2重縮退（別の $M_z$ セクターなのでトンネル分裂なし）。
- $P=0$ の固有状態は並進対称で空間秩序なし。DDI の効果は密度相関に現れる。
- $V_{++}(0)=c_0+c_1-2d<0$ で McGuire 型の自己束縛（重心が非局在化したクラスター）。$n_k$ が広がるので $k_{\max}$ の収束が厳しくなる。
- セクター次元が極めて小さく、大きい $N$ でも ED で扱える。

### 2.2 $M_z=0$ での磁区

一様なヘッドトゥテイルは作れない。候補は $+1$ 領域と $-1$ 領域に分かれた状態。$N_0=0$ に制限すれば **$m=\pm1$ 二成分の非混和（相分離）** と同じ。

**平均場の目安**（長波長の値）

$$
g_{++}=g_{--}=c_0+c_1-2d,\qquad g_{+-}=c_0-c_1+2d,\qquad g_{+-}>\sqrt{g_{++}g_{--}}\iff d>\frac{c_1}{2}
$$

粗い見積もり（$c_1$ のスピン交換 $\lvert{+}{-}\rangle\leftrightarrow\lvert00\rangle$、有限 $q$、δ関数項を無視）。ED の $d_c\approx(0.7$–$1)c_1$ と同じ桁。

**運動量空間での判定量**

$$
S_{FF}(q)=\frac1N\langle\hat F_z(q)\hat F_z(-q)\rangle,\qquad\text{磁区2つなら }S_{FF}(2\pi/L)\simeq\frac{4}{\pi^2}N\ (\propto N)
$$

一重項液体では $O(1)$。$S_{FF}(q_1)/N$ が $N$ によらず残るかが判定基準。既存の $\rho_2^{FF}(q)$ に自己項 $\langle N_++N_-\rangle$ を足せば得られる。実空間では $\mathrm{CFzFz}(x)$ が $x\approx0$ で正、$L/2$ で負、$L/4$ 付近で符号反転。

**補助的な判定**：$\delta E(N)=E(M_z{=}0)-E(M_z{=}N)$ が $\propto N$ なら一重項液体が準安定、境界エネルギーで頭打ちなら磁区。

### 2.3 横並び（サイドバイサイド）

鎖に垂直（例えば $x$）にそろった状態：1原子あたり $\lvert{\to}\rangle=\frac12(\lvert{+}1\rangle+\sqrt2\lvert0\rangle+\lvert{-}1\rangle)$、全 $M_z$ の重ね合わせ。$d>0$（磁場が鎖に平行）では $-1/2$ 倍の斥力となり基底状態の候補にならない。$\theta=90^\circ$ で役割が入れ替わる。

---

## 3. 崩壊と実験上の注意

### 3.1 計算で崩壊しない理由

単一横モード射影した $V_{\rm 1D}(x)$ は $x=0$ で有限で、純1次元の引力ボソンは崩壊せず McGuire 束縛状態（$E\propto-N^3$）になる。崩壊を止めているのは横方向凍結の仮定であり、$k_{\max}$ は束縛状態の分解能を決めるだけ（収束確認の対象）。

### 3.2 平均場の不安定性

$$
g_{++}(q\to0)=c_0+c_1-2d=\frac{2\hbar^2}{Ml^2}(a_2-a_{dd})
$$

自己束縛の閾値 $d>(c_0+c_1)/2$ は偏極チャネルの $\varepsilon_{dd}=a_{dd}/a_2>1$ と一致。双極子を長軸に沿わせた細長い配置での崩壊に対応。

### 3.3 準1次元自己束縛状態の崩壊

束縛状態の大きさ $\xi\simeq2\hbar^2/(M\lvert g_{++}\rvert N)$ が $l$ 程度まで縮むと3次元的に崩壊。接触相互作用の閾値 $N\lvert a\rvert/l\approx0.67$ をコード単位（$\hbar^2/2M=1$）にすると

$$
N\,\lvert g_{++}\rvert\,l\lesssim2.7\quad(\text{目安。双極子の異方性で変わる})
$$

### 3.4 量子揺らぎと三体損失

- Dy, Er では LHY 補正が安定化し量子液滴になる（Chomaz et al. 2016 ほか）。準1次元の LHY は Edler et al. (2017)。
- Cr では散乱長を下げると崩壊・爆発（Lahaye et al. PRL 2008、d 波崩壊）。
- 自己束縛で密度が上がると三体損失が寿命を決める。

### 3.5 スピノールに特有：双極子緩和（実験上最も厳しい点）

全偏極状態（最低ゼーマン準位）は緩和しないが、一重項側や $M_z=0$ の磁区は $m=0,\pm1$ を含み、$\Delta m\neq0$ の DDI 項で緩和する。巨大磁気モーメントの原子では速い。Cr スピノール実験は極低磁場で実施（Pasquiou et al. PRL 2011）。本模型は単一横モード近似でこの過程を除いているので、制約として明記する。

### 3.6 安全な窓

| 現象 | 条件 | $c_0=1$, $c_1=0.3$ |
|---|---|---|
| $M_z=0$ での磁区形成 | $d>c_1/2$ | $d>0.15$ |
| 偏極チャネルの自己束縛・崩壊の危険（$\varepsilon_{dd}>1$） | $d>(c_0+c_1)/2$ | $d>0.65$ |

- スキャンの主範囲は $c_1/2<d<(c_0+c_1)/2$。$c_1/c_0$ が小さいほど窓が広い。
- $d>(c_0+c_1)/2$ の結果は「1次元模型の範囲での自己束縛傾向」に留め、崩壊の有無は横自由度と LHY が必要と明記。
- 各点で $N\lvert g_{++}\rvert l$ を記録。
- 自然な $\varepsilon_{dd}$ の目安：Cr 約 0.15、Er 約 0.4–0.7、Dy 約 1 前後（散乱長は Feshbach 共鳴で変わる）。

---

## 4. 予備的な数値結果（Python 移植版 ED、Julia 版と同一アルゴリズム）

共通：$k_{\max}=5$、$L=N\cdot2\pi/4$、$\hbar^2/2M=1$、$P=0$、$c_0=1$、$c_1=0.3$、$l=0.3$、規約 A。

**検算**
- $d=0$：$N=5$, $M_z=1$ で $E_0=0.87644746$、$E_1=1.02528134$（既存 Julia 結果と一致。$6\times10^{-9}$ のずれは旧コードの Float32 による）。
- Wigner–Eckart：$\langle H_{dd}\rangle_{M=1}/\langle H_{dd}\rangle_{M=0}=-0.5000$（$N=3,5$）。$N=3$ の $S=3$ 多重項で $M=2$ の値が 0（$3M^2-12$ に比例）。

**$E(M_z)$ のスキャン**（$N=5$）

| $d$ | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 |
|---|---|---|---|---|---|---|
| $E(M_z{=}0)$ | 0.876 | 0.846 | 0.810 | 0.771 | 0.687 | 0.554 |
| $E(M_z{=}5)$ | 1.287 | 1.075 | 0.859 | 0.639 | 0.186 | −0.543 |
| 最低の $M_z$ | 0 | 0 | 0 | 5 | 5 | 5 |

$N=4$ でも $d=0.2$–$0.3$ の間で $M_z=0\to N$（$d_c/c_1\approx0.7$–$1$）。有限系ではセクター間の準位交差。

**余った原子のスピン**：$d>0$ でも奇数系の三重項では $M_z=0$（鎖に垂直）が下がる。$l=0.01$–$1$ で符号不変。接触点での局所反強磁性相関（$\mathrm{CFzFz}(0)<0$）による。

**$M_z=0$ 固定での接触点の二体スピン重み**（$N=4$）

| $d$ | F=0 | F=2, \|M\|=2 | F=2, \|M\|=1 | F=2, M=0 |
|---|---|---|---|---|
| 0 | 0.663 | 0.135 | 0.135 | 0.067 |
| 0.3 | 0.638 | 0.042 | 0.127 | 0.193 |
| 0.8 | 0.636 | 0.029 | 0.098 | 0.237 |
| 1.2 | 0.639 | 0.030 | 0.088 | 0.243 |

- 一重項相関は $d/c_1=4$ でもほぼ不変（ランダムなら 1/6）。
- $\lvert M\rvert=2$ が減り $M=0$ が増えるのは、$M_z=0$ では $-3dF_zF_z$ が $+\frac{3d}{2L}(N_++N_-)$、すなわち正の二次ゼーマン的に働くため（$1/L$ スケール）。$l=0.05$–$1$ で同傾向。
- 小さい系では磁区の境界コストが大きく磁区を作れないための見かけ上の残存と考えられる。$d=0.8$ で $\delta E$ は $N=4$ で 0.83、$N=5$ で 1.10（比 1.33 ≈ 5/4）→ $N\le5$ では磁区はまだ見えない。$N\gtrsim8$ が必要 → NQS。

**偏極側の密度相関**（$N=4$, $M_z=4$）：$d$ 増加で $g_2(L/2)$ が $0.88\to0.64$、$g_2(0)$ が $0.49\to0.71$（$d=1.2$）。集まり始めの兆候。$N=5$, $d=1.2$, $l=0.3$ で $N\lvert g_{++}\rvert l=1.65$（§3.3 の目安 2.7 に接近）。

---

## 5. コード（作成済み）

- `exact_hamiltonian_dd.jl`：$H=H_0+d\,H_{dd}$ を別々に返す（$d$ スキャンはセクターごとに1回の構築で済む）。形状因子に `SpecialFunctions.expint`。占有セルのみのループ。Float64 化。
- `dd_scan.jl`：$M_z=0,\dots,N$ と $d$ のリストで $E(M_z,d)$ を出力。$d=0$ での $\langle H_{dd}\rangle$ による Wigner–Eckart 検算。$q_Z$ 引数あり。

**次の実装候補**
- δ関数項の規約フラグ `include_delta`。
- 二体スピン密度行列からの F=0／F=2 各 $M$ の重み（Python 版で作成済み、Julia へ移植）。
- $S_{FF}(q)$ の出力。

---

## 6. 計算開始前に決めること

1. δ関数項の規約（A か B か）。
2. $l$ の値（長距離性を示すなら $l\sim0.5$–$1$ も計算）。
3. $q_Z$ を入れるか。
4. $M_z=N$ セクターでの $k_{\max}$ の収束（特に $d>(c_0+c_1)/2$）。
5. スキャン範囲は §3.6 の安全な窓を主とする。

**確認したい計算**
- $k_{\max}=6,7$ と $N=4,6$ で $d_c$ と余った原子のスピンの向きを確認。
- 偶数系の偶奇効果 $\Delta_P(N)$ が転移前後で有限→0 になるか。
- $S_{FF}(q_1)/N$ と $\delta E(N)$ で磁区の出現を判定（大きい $N$ は NQS）。

---

## 7. 先行研究

### 7.1 準1次元 DDI の有効ポテンシャル

- S. Sinha, L. Santos, *Cold dipolar gases in quasi-one-dimensional geometries*, PRL **99**, 140406 (2007). [arXiv:0705.1668](https://ar5iv.labs.arxiv.org/html/0705.1668)
  実空間 $V_{1d}(x)\propto2\sqrt t-\sqrt\pi(1+2t)e^t\mathrm{erfc}\sqrt t$、運動量空間 $\tilde V_{1d}(k)\propto1-\sigma e^\sigma\Gamma(0,\sigma)$。傾いた双極子は $\alpha\in[-1/2,1]$ を掛ける。
- F. Deuretzbacher, J. C. Cremon, S. M. Reimann, *Ground-state properties of few dipolar bosons in a quasi-one-dimensional harmonic trap*, PRA **81**, 063616 (2010)（ルンド大学）。[arXiv:0909.1192](https://ar5iv.labs.arxiv.org/html/0909.1192)、[Lund University Publications](https://lup.lub.lu.se/record/1630849)
  $V_{dd}(x)=U_{dd}\tilde V_{dd}(\lvert x\rvert/l_\perp)$、$U_{dd}=-d^2[1+3\cos2\theta]/(8l_\perp^3)$。$l_\perp\to0$ で δ関数（幅約 $5l_\perp$）に近づく。arXiv 版に erratum への言及あり（最新版を確認）。
- M. Zdziennicki, M. Ślusarczyk, K. Pawłowski, K. Jachymski, *Effective Interactions in Quasi-One-Dimensional Dipolar Quantum Gases* (2025)（ワルシャワ大学・ポーランド科学アカデミー）。[arXiv:2506.19618](https://arxiv.org/html/2506.19618v2)
  単一横モード近似の式 (11)（$-(4/3)\delta(u)$ 項を含む）と、多モードによる短距離での補正。Dy, Er を想定。スピノールは扱わない。

### 7.2 スピンのない双極子ボソンの1次元多体

- [Variational Bethe Ansatz approach for dipolar one-dimensional bosons (arXiv:1910.05965)](https://ar5iv.labs.arxiv.org/html/1910.05965)
- [Self-bound many-body states of quasi-1D dipolar Fermi gases: Bose–Fermi mappings for generalized contact interactions (arXiv:1306.0405)](https://ar5iv.arxiv.org/html/1306.0405)

### 7.3 スピノール DDI

- Y. Kawaguchi, H. Saito, M. Ueda, *Spontaneous Circulation in Ground-State Spinor Dipolar BECs*, PRL **97**, 130404 (2006). [cond-mat/0606288](https://arxiv.org/pdf/cond-mat/0606288)
- Y. Kawaguchi, H. Saito, M. Ueda, *Can Spinor Dipolar Effects be Observed in BECs?*, PRL **98**, 110406 (2007). [cond-mat/0611131](https://arxiv.org/abs/cond-mat/0611131)
- *How to observe dipolar effects in spinor BECs*. [arXiv:1010.0165](https://arxiv.org/pdf/1010.0165)
- Y. Kawaguchi, M. Ueda, *Spinor Bose–Einstein condensates*, Phys. Rep. **520**, 253 (2012)
- S. K. Adhikari, *Quasi-one-dimensional soliton in a self-repulsive spin-orbit-coupled dipolar spin-half and spin-one condensates*. [arXiv:2601.12412](https://arxiv.org/abs/2601.12412v2)
  スピン1準1次元（平均場）、鎖方向偏極の DDI 引力によるソリトン、横積分を運動量空間で実行。

### 7.4 崩壊・液滴・緩和

- R. Edler et al., *Quantum Fluctuations in Quasi-One-Dimensional Dipolar BECs*, PRL **119**, 050403 (2017). [arXiv:1610.09176](https://ar5iv.arxiv.org/html/1610.09176)
- L. Chomaz et al., PRX **6**, 041039 (2016)（Er の量子液滴）。[erbium.at](https://www.erbium.at/FF/wp-publications/chomaz2016/)
- Lahaye et al., PRL (2008)（Cr の d 波崩壊）
- Pasquiou et al., PRL (2011)（Cr スピノールの極低磁場での自発的消磁）

### 7.5 未確認・要調査

- 調べた範囲では、1次元スピン1双極子ボソンを多体（平均場を超えて）で扱い一重項対との競合を論じた研究は見つからなかった。検索語："spin-1 dipolar bosons one-dimensional exact diagonalization"、"spinor dipolar Tonks"、"dipolar spin-1 chain singlet"。
- 交換留学生の所属グループ（ルンドの可能性）の現在の研究内容。確認したい点：δ関数項の規約、多モード補正、スピン自由度への拡張予定。
