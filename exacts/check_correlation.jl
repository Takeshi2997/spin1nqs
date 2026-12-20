using Printf

pair_kinetic(l, L, h) = 2h * (2π * l / L)^2

function bisect(f, a, b; tol = 1e-15, maxit = 300)
    fa = f(a)
    for _ in 1:maxit
        m = (a + b) / 2
        fm = f(m)
        (sign(fm) == sign(fa)) ? (a = m; fa = fm) : (b = m)
        abs(b - a) < tol * max(1.0, abs(m)) && break
    end
    (a + b) / 2
end

"""切断空間の固有値 E'：Σ 1/(ε_ℓ - E') = -L/u_b"""
function truncated_energy(ub, L, h, kc)
    S(E) = sum(1 / (pair_kinetic(l, L, h) - E) for l in -kc:kc)
    if ub < 0       # 束縛状態 E' < 0
        f = E -> S(E) + L / ub        # E → -∞ で負、E → 0⁻ で +∞
        lo = -1.0
        while f(lo) > 0
            lo *= 2
        end
        return bisect(f, lo, -1e-300)
    else            # 0 < E' < ε_1
        e1 = pair_kinetic(1, L, h)
        g = E -> S(E) + L / ub        # E → 0⁺ で -∞、E → ε_1⁻ で +∞
        return bisect(g, e1 * 1e-14, e1 * (1 - 1e-14))
    end
end

function main()
    k_max = 64
    L_box = 16 * π 
    hbar2_over_2m = 1.0
    c0 = 0.0
    c1 = 2.0
    nx = 5001
    x = collect(range(-L_box / 2, L_box / 2, length = nx))
    ch = "singlet"

    u  = c0 - 2 * c1

    # --- 連続系（周期 L）の厳密解
    if ch == "singlet"
        κ = bisect(k -> k * tanh(k * L_box / 2) - abs(u) / (4 * hbar2_over_2m), 1e-12, abs(u) / (4 * hbar2_over_2m) + 10 / L_box)
        Eex = -2 * hbar2_over_2m * κ^2
        norm_ex = L_box / 2 + sinh(κ * L_box) / (2κ)
        gex = x -> L_box * cosh(κ * (abs(x) - L_box / 2))^2 / norm_ex
    else
        k = bisect(k -> k * tan(k * L_box / 2) - u / (4 * hbar2_over_2m), 1e-12, π / L_box * (1 - 1e-12))
        Eex = 2 * hbar2_over_2m * k^2
        norm_ex = L_box / 2 + sin(k * L_box) / (2k)
        gex = x -> L_box * cos(k * (abs(x) - L_box / 2))^2 / norm_ex
    end

    # --- 切断空間の厳密解（ED と一致すべき）
    Etr = -1.7190878642
    ls = collect(-k_max:k_max)
    ψl = [1 / (pair_kinetic(l, L_box, hbar2_over_2m) - Etr) for l in ls]
    gtr(x) = abs2(sum(ψl .* cis.(2π .* ls .* x ./ L_box))) / sum(abs2, ψl)

    open("check.txt", "w") do io
        @printf(io, "x, g_rho_exact, g_rho_truncated")
        @printf(io, "\n")
        for ix in 1:nx
            @printf(io, "%.6f, %.10e, %.10e", x[ix], gex(x[ix]), gtr(x[ix]))
            @printf(io, "\n")
        end
    end
 
    @printf("E'(厳密解)   = %.10f\n", Eex)
end

main()
