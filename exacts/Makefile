# ============================================================
# ED による境界探し（ed_scan.jl）のパラメータ走査
#
# 例:
#   make                       # 既定の NS × KMAXS × RATIOS をすべて計算
#   make -j2                   # 2 本並列
#   make RATIOS="0.1 0.15 0.2 0.25" NS="4 6"     # 走査範囲を上書き
#   make LPERN=1.5707963267948966                # 密度一定（L = LPERN*N）で計算
#   make OPTS="k1=true channel=true wsym=true"   # 重い診断量も計算
#   make summary               # 結果を results/summary.csv にまとめる
#   make fidelity OPTS="k1=false savegs=true"    # 忠実度感受率（savegs=true で計算した後）
#   make check                 # 小さな系で動作確認
#   make clean
# ============================================================

JULIA   ?= julia
NS      ?= 4 6 8
KMAXS   ?= 6
RATIOS  ?= 0.0 0.2 0.4 0.6 1.0
U0      ?= 3.0
L       ?= 12.566370614359172
LPERN   ?=
OPTS    ?= k1=true channel=false wsym=false savegs=false
OUT     ?= ../data/results

# 長さの指定（LPERN があれば密度一定、なければ L 固定）
LARG := $(if $(strip $(LPERN)),LperN=$(LPERN),L=$(L))
LTAG := $(if $(strip $(LPERN)),LN$(LPERN),L$(L))

SRC := ed_scan.jl ed_lib.jl exact_hamiltonian.jl

# 1 点ぶんのターゲットを生成する
# $(1)=N, $(2)=kmax, $(3)=ratio
define RUN_template
$(OUT)/u$(U0)_$(LTAG)/N$(1)_k$(2)_r$(3).csv: $(SRC)
	@mkdir -p $$(dir $$@)
	$(JULIA) ed_scan.jl N=$(1) kmax=$(2) ratio=$(3) u0=$(U0) $(LARG) $(OPTS) outfile=$$@
TARGETS += $(OUT)/u$(U0)_$(LTAG)/N$(1)_k$(2)_r$(3).csv
endef

$(foreach n,$(NS),$(foreach k,$(KMAXS),$(foreach r,$(RATIOS),$(eval $(call RUN_template,$(n),$(k),$(r))))))

SUMMARY := $(OUT)/u$(U0)_$(LTAG)/summary.csv

.PHONY: all scan summary fidelity check clean list

all: scan summary

scan: $(TARGETS)

# 各点の CSV（ヘッダ + 1 行）を 1 つにまとめる
summary: $(TARGETS)
	@awk 'FNR==1 && NR!=1 {next} {print}' $(TARGETS) > $(SUMMARY)
	@echo "→ $(SUMMARY)"

# savegs=true で保存した基底状態から、N・kmax ごとに忠実度感受率を計算
fidelity:
	@for n in $(NS); do for k in $(KMAXS); do \
	  files=$$(ls $(OUT)/u$(U0)_$(LTAG)/N$${n}_k$${k}_r*_gs.jls 2>/dev/null); \
	  if [ -n "$$files" ]; then \
	    $(JULIA) fidelity.jl $(OUT)/u$(U0)_$(LTAG)/fidelity_N$${n}_k$${k}.csv $$files; \
	  else echo "N=$$n kmax=$$k: *_gs.jls がありません（OPTS に savegs=true を付けて計算してください）"; fi; \
	done; done

# 動作確認: 点 A, D 相当の小さな計算（N=4, kmax=5）
check:
	@mkdir -p $(OUT)/check
	$(JULIA) ed_scan.jl N=4 kmax=5 ratio=0.0 c2=2.0 L=$(L) k1=true outfile=$(OUT)/check/A_N4_k5.csv
	$(JULIA) ed_scan.jl N=4 kmax=5 ratio=1.0 c2=3.0 L=$(L) k1=true outfile=$(OUT)/check/D_N4_k5.csv
	@echo "期待値: A は E2=-2.0000, dE≈-0.6〜-0.67 / D は E2=-1.1250, dE≈+0.06〜+0.08、どちらも F=0"

list:
	@printf '%s\n' $(TARGETS)

exact:
    julia ./exacts/ed_main.jl

clean:
	rm -rf $(OUT)
