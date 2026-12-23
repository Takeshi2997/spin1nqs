export JULIA_CUDA_MEMORY_POOL:=none

JULIA ?= julia --project
ED_JULIA ?= julia --project=..
K     := 5
C1    := 0.2

.PHONY: help main chain post postcompare test compare check clean \
        ed ed-scan ed-summary ed-fidelity ed-check ed-exact ed-list ed-clean

help:
	@echo "=== NQS / post / tests (run from project root) ==="
	@echo "  make main          Run NQS training (src/main.jl)"
	@echo "  make chain         Run N-scan chain (src/main_chain.jl)"
	@echo "  make post          Run post-processing (posts/post.jl; optional SRC=dir EPOCH=n)"
	@echo "  make postcompare   Compare NQS and ED (posts/post_compare.jl)"
	@echo "  make test          Run regression tests (tests/runtests.jl)"
	@echo "  make compare       Run tests/ed_from_kernel.jl"
	@echo "  make check         Run tests/check.jl"
	@echo "  make clean         Remove temporary files in root"
	@echo ""
	@echo "=== ED (delegated to exacts/Makefile) ==="
	@echo "  make ed            Run scan + summary (exacts: all)"
	@echo "  make ed-scan       Run ED parameter scan"
	@echo "  make ed-summary    Aggregate ED CSV results into summary.csv"
	@echo "  make ed-fidelity   Compute fidelity susceptibility"
	@echo "  make ed-check      Quick sanity check (N=4, kmax=5)"
	@echo "  make ed-exact      Run exacts/ed_main.jl"
	@echo "  make ed-list       List ED scan targets"
	@echo "  make ed-clean      Remove ED output directory"

# --- NQS / post / tests ---

main:
	CUDA_VISIBLE_DEVICES=0 $(JULIA) src/main.jl ./params/config_server.toml

data/ckpt_N8.jld2:
	$(JULIA) src/main_chain.jl --params ./params/config_server.toml --k_max 3 --n 8 --c1 $(C1) --n_epochs 50000 \
	    --init fresh --out $@

data/ckpt_N12.jld2: data/ckpt_N8.jld2
	$(JULIA) src/main_chain.jl --params ./params/config_server.toml --k_max 3 --n 12 --c1 $(C1) --n_epochs 20000 \
	    --init data/ckpt_N8.jld2

chain: data/ckpt_N12.jld2

post:
	$(JULIA) posts/post.jl $(SRC) $(EPOCH)

postcompare:
	$(JULIA) posts/post_compare.jl ./params/config_server.toml

test:
	$(JULIA) tests/runtests.jl ./params/config_server.toml

compare:
	$(JULIA) tests/ed_from_kernel.jl

check:
	$(JULIA) tests/check.jl ./params/config_server.toml

clean:
	rm -f *.txt *.png *.dat nohup.out
	rm -rf core

# --- ED (delegated to exacts/Makefile) ---

ed:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" all

ed-scan:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" scan

ed-summary:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" summary

ed-fidelity:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" fidelity

ed-check:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" check

ed-exact:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" exact

ed-list:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" list

ed-clean:
	$(MAKE) -C exacts JULIA="$(ED_JULIA)" clean
