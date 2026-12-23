# spin1nqs

スピン1リング系ボゾン多体系の NQS（Neural Quantum States）および厳密対角化（ED）による研究リポジトリ。

## ディレクトリ構成

| パス | 役割 |
|---|---|
| `src/` | NQS 本体（モデル・サンプラー・ハミルトニアン・最適化） |
| `exacts/` | 厳密対角化（ED）およびパラメータ走査 |
| `posts/` | NQS 結果の後処理・ED 比較 |
| `tests/` | 回帰テスト・独立 ED 参照値チェック |
| `params/` | 設定ファイル（`config_local.toml`, `config_server.toml`） |
| `report/` | NQS の計算状況をスマホ確認用に取得・レポート生成（`scp_data/` を参照） |
| `doc/` | 文献・資料 PDF |
| `notes/` | 研究ノート（Obsidian Vault の片方向ミラー、Git 管理用） |
| `calc/` | Excel で成形・集計したファイル |
| `data/` | ローカル PC でのテスト実行結果（Git 管理外） |
| `data_server/` | サーバーからコピーしてきた計算結果（Git 管理外） |
| `scp_data/` | NQS の計算状況をスマホ確認するために取得したデータ（`report/` から参照、Git 管理外） |

## 実行方法（プロジェクトルート基準）

ルートに [Makefile](Makefile) を統合しています。Julia 環境はルートの `Project.toml` / `Manifest.toml`（`--project`）を使用します。

```bash
make help          # ターゲット一覧を表示
make main          # NQS 学習 (src/main.jl)
make chain         # N スキャン連鎖計算 (src/main_chain.jl)
make post          # 後処理 (posts/post.jl)
make postcompare   # NQS と ED の比較 (posts/post_compare.jl)
make test          # 回帰テスト (tests/runtests.jl)

make ed            # ED 走査 + summary.csv (exacts/Makefile に委譲)
make ed-scan       # ED パラメータ走査
make ed-check      # ED 動作確認 (N=4, kmax=5)
make ed-exact      # exacts/ed_main.jl
```

## 研究ノートの運用

- 正本は Obsidian Vault 側のフォルダ `D:\TakeshiNoVault\2. Literature notes\Reports\Spin1NQS`（編集は正本側のみ）。
- 区切りごとに `sync_notes.bat` をダブルクリックして `notes/` にミラー反映し、Git にコミットします。
  - 差分確認のみ行う場合: `.\sync_notes.ps1 -DryRun`

## メモ

- `"./data/20260710_estimated"` は `k_max = 1, N = 6` の基底状態がほぼ得られた結果。
- `"./data_server/20260810_estimated"` は `k_max = 5, N = 6` の基底状態がほぼ得られた結果。
- `"./data_server/20261013_estimated"` は `k_max = 3, N = 4` の基底状態がほぼ得られた結果。
- blurred sampling 実装
- minSR 実装
