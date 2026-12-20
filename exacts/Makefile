# ============================================================
# ED による境界探し（ed_scan.jl）のパラメータ走査
#
# 例:
#   make                       # 既定の NS × KMAXS × RATIOS をすべて計算
#   make -j2                   # 2 本並列
#   make RATIOS="0.1 0.15 0.2 0.25" NS="4 6"     # 走査範囲を上書き
#   make LPERN=1.5707963267948966                # 密度一定（L = LPERN*N）で計算
#   make OPTS="k1=true channel=true wsym=true"   # 重い診断量も計算
#   make RENORM=false          # 裸の結合（くりこみなし）で計算。結果は *_bare フォルダに分かれる
#   make summary               # 結果を results/summary.csv にまとめる
#   make fidelity OPTS="k1=false savegs=true"    # 忠実度感受率（savegs=true で計算した後）
#   make check                 # 小さな系で動作確認
#   make clean
# ============================================================

JULIA   ?= julia
NS      ?= 4 6 8
KMAXS   ?= 6
RATIOS  ?= 0.0 0.2 0.4 0.6 1.0
U0      ?= 8.0
L       ?= 6.283185307179586
LPERN   ?=
RENORM  ?= true
OPTS    ?= k1=true channel=false wsym=false savegs=false
OUT     ?= ../data/results

# 長さの指定（LPERN があれば密度一定、なければ L 固定）
LARG := $(if $(strip $(LPERN)),LperN=$(LPERN),L=$(L))
LTAG := $(if $(strip $(LPERN)),LN$(LPERN),L$(L))
DIR  := $(OUT)/u$(U0)_$(LTAG)$(if $(filter false,$(RENORM)),_bare,)

SRC := ed_scan.jl ed_lib.jl exact_hamiltonian.jl

# 1 点ぶんのターゲットを生成する
# $(1)=N, $(2)=kmax, $(3)=ratio
define RUN_template
$(DIR)/N$(1)_k$(2)_r$(3).csv: $(SRC)
	@mkdir -p $$(dir $$@)
	$(JULIA) ed_scan.jl N=$(1) kmax=$(2) ratio=$(3) u0=$(U0) $(LARG) renorm=$(RENORM) $(OPTS) outfile=$$@
TARGETS += $(DIR)/N$(1)_k$(2)_r$(3).csv
endef

$(foreach n,$(NS),$(foreach k,$(KMAXS),$(foreach r,$(RATIOS),$(eval $(call RUN_template,$(n),$(k),$(r))))))

SUMMARY := $(DIR)/summary.csv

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
	  files=$$(ls $(DIR)/N$${n}_k$${k}_r*_gs.jls 2>/dev/null); \
	  if [ -n "$$files" ]; then \
	    $(JULIA) fidelity.jl $(DIR)/fidelity_N$${n}_k$${k}.csv $$files; \
	  else echo "N=$$n kmax=$$k: *_gs.jls がありません（OPTS に savegs=true を付けて計算してください）"; fi; \
	done; done

# 動作確認: 点 A, D 相当の小さな計算（N=4, kmax=5）
check:
	@mkdir -p $(OUT)/check
	$(JULIA) ed_scan.jl N=4 kmax=5 ratio=0.0 c2=2.0 L=$(L) k1=true outfile=$(OUT)/check/A_N4_k5.csv
	$(JULIA) ed_scan.jl N=4 kmax=5 ratio=1.0 c2=3.0 L=$(L) k1=true outfile=$(OUT)/check/D_N4_k5.csv
	@echo "期待値: E2 は A で -2.0000、D で -1.1250、どちらも F=0（ΔE は L=2π では未確認）"

exact:
	$(JULIA) ed_main.jl

list:
	@printf '%s\n' $(TARGETS)

clean:
	rm -rf $(OUT)
