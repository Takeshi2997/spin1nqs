#!/usr/bin/env julia
#=
fidelity.jl : ed_scan.jl が保存した基底状態（*_gs.jls）から忠実度感受率を計算する

使い方:
  julia fidelity.jl out.csv results/N8_k6_r0.1000_gs.jls results/N8_k6_r0.2000_gs.jls ...

同じ N, kmax, L, 次元の状態を ratio の順に並べ、隣り合う組ごとに
  χ_F = 2(1 - |⟨ψ(r)|ψ(r+Δr)⟩|) / Δr²
を出力する。ピークの高さが N より速く増えれば量子相転移の兆候。
=#
using Serialization
using LinearAlgebra
using Printf

function main(args)
    length(args) >= 3 || error("使い方: julia fidelity.jl out.csv a_gs.jls b_gs.jls ...")
    out = args[1]
    data = [deserialize(f) for f in args[2:end]]
    sort!(data, by = d -> d["ratio"])
    open(out, "w") do io
        println(io, "N,kmax,L,ratio_mid,dratio,overlap,chi_F,chi_F_per_N")
        for i in 1:length(data)-1
            a, b = data[i], data[i+1]
            same = a["N"] == b["N"] && a["kmax"] == b["kmax"] && a["dim"] == b["dim"] &&
                   isapprox(a["L"], b["L"])
            if !same
                @warn "基底が異なる組を飛ばします" a["ratio"] b["ratio"]
                continue
            end
            ov = abs(dot(a["gs"], b["gs"]))
            dr = b["ratio"] - a["ratio"]
            chi = 2 * (1 - ov) / dr^2
            @printf(io, "%d,%d,%.6f,%.6f,%.6f,%.12f,%.6e,%.6e\n",
                    a["N"], a["kmax"], a["L"], (a["ratio"] + b["ratio"]) / 2, dr, ov, chi, chi / a["N"])
        end
    end
    println("→ ", out)
end

main(ARGS)
