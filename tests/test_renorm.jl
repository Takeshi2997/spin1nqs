#!/usr/bin/env julia
"""
tests/test_renorm.jl — くりこみモジュール (src/renorm.jl) の CPU 完結テスト

GPU 不要。サーバーまたはローカルで以下を実行して、
src/renorm.jl と exacts/ed_scan.jl のくりこみ計算・設定解決ロジックを検証する:
    julia --project tests/test_renorm.jl
"""

using Test
using TOML

include("../src/renorm.jl")
using .Renorm

# exacts/ed_scan.jl の参照実装と完全に同一の関数を独立チェック
function ed_pair_kinetic(l, L, h)
    return 2h * (2π * l / L)^2
end

@testset "Renorm: 2体くりこみの厳密一致と固有値条件" begin
    L = 2π
    h = 1.0
    U0 = 8.0

    for kc in (4, 6, 10, 16)
        for r in (-10.0, -3.0, -1.0, 0.0, 0.3, 0.35, 0.42, 0.6, 1.0)
            cc = couplings_from_u0_ratio(U0, r)
            rn = renormalize(cc.c0, cc.c1, L, h, kc)

            # 物理結合の恒等式
            @test isapprox(rn.u0, -U0; atol = 1e-13)
            @test isapprox(rn.u2, cc.c0 + cc.c1; atol = 1e-13)
            @test isapprox(rn.c0b - 2rn.c1b, rn.u0b; atol = 1e-13)
            @test isapprox(rn.c0b + rn.c1b, rn.u2b; atol = 1e-13)

            # 切断空間の 2 粒子固有値条件: 1 = -(u_b / L) Σ_{|l|≤kc} 1 / (ε_l - E)
            E0 = ring_two_body_energy(rn.u0, L, h)
            lhs0 = -(rn.u0b / L) * sum(1.0 / (ed_pair_kinetic(l, L, h) - E0) for l in -kc:kc)
            @test isapprox(lhs0, 1.0; atol = 1e-13)

            if rn.u2 != 0.0
                E2 = ring_two_body_energy(rn.u2, L, h)
                lhs2 = -(rn.u2b / L) * sum(1.0 / (ed_pair_kinetic(l, L, h) - E2) for l in -kc:kc)
                @test isapprox(lhs2, 1.0; atol = 1e-13)
            else
                @test rn.u2b == 0.0
            end

            # 有限カットオフでは高運動量モード欠落を補うため裸の引力は強くなる (u0b < u0 < 0)
            @test rn.u0b < rn.u0 < 0.0
            @test rn.d0 > 0.0
            @test rn.d2 > 0.0
        end
    end
end

@testset "Renorm: resolve_system_params の後方互換と新設定" begin
    # 1. 旧 config_server.toml (L_box なし, renorm なし) → 旧規約を維持
    cfg_old = TOML.parsefile(joinpath(@__DIR__, "..", "params", "config_server.toml"))
    sp_old = resolve_system_params(cfg_old["system"])
    @test sp_old.renorm == false
    @test sp_old.target_P == 0
    @test isapprox(sp_old.L_box, sp_old.n_particles * (2π / 4); atol = 1e-14)
    @test sp_old.c0b == sp_old.c0
    @test sp_old.c1b == sp_old.c1
    @test sp_old.d0 == 1.0 && sp_old.d2 == 1.0

    # 2. 新 config_u8_ring.toml (L = 2π, U0 = 8.0, renorm = true)
    cfg_new = TOML.parsefile(joinpath(@__DIR__, "..", "params", "config_u8_ring.toml"))
    sp_new = resolve_system_params(cfg_new["system"])
    @test sp_new.renorm == true
    @test isapprox(sp_new.L_box, 2π; atol = 1e-14)
    @test isapprox(sp_new.u0, -8.0; atol = 1e-13)
    @test sp_new.c0b != sp_new.c0 || sp_new.c1b != sp_new.c1

    # 3. 保存用 resolved_dict が TOML.print できること
    d = resolved_dict(sp_new)
    buf = IOBuffer()
    TOML.print(buf, Dict("resolved" => d))
    @test !isempty(String(take!(buf)))
end

println("test_renorm.jl: 全テスト通過 ✓")
