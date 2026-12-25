# Rows of the three draft tables of the newsvendor subsection from the saved results e1 (order for period 301), k1 and m1 (51 orders).
using Serialization, Statistics, Printf
se(x) = std(x) / sqrt(length(x)); here = @__DIR__; j_of(bs, b) = findfirst(p -> first(p) == b, bs)
pc(m, k) = 100m[1] / m[k]
lead(A, m, rivals, w) = (B = rivals[argmin(m[rivals])]; (B, 100(m[B] / m[w] - 1), 100se(A[B, :] - A[w, :]) / m[w]))
signed(x, s) = @sprintf("\$%s%.1f\\pm%.1f\$", x < 0 ? "-" : "", abs(x), s)

println("% Items by modes. Bold when the better WPF and the best other method are at least two points and two standard errors apart.")
settings, bs, jobs, out = deserialize(joinpath(here, "screen2-e1.jls")); j = j_of(bs, 4.0); allse = Float64[]
for d in (1, 2, 5, 10), n in 1:4
        A = stack([out[i][j, :] for i in eachindex(jobs) if jobs[i][1].dims == d && length(jobs[i][1].probs) == n && jobs[i][1].ρ == 4]); m = vec(mean(A, dims = 2))
        w = argmin(m[8:9]) + 7; B, x, s = lead(A, m, 2:7, w); clear = abs(pc(m, w) - pc(m, B)) >= 2 && abs(x) >= 2s; win = x > 0 ? w : B
        append!(allse, [100std(A[k, :] - m[k] / m[1] * A[1, :]) / sqrt(size(A, 2)) / m[1] * (m[1] / m[k])^2 for k in 2:9])
        println(n == 1 ? "\$$d\$" : "", " & \$$n\$ & ", join([(v = @sprintf("%.1f", pc(m, k)); clear && k == win ? "\\textbf{$v}" : v) for k in 2:9], " & "), " & ", signed(x, s), " \\\\", n == 4 ? "\n\\addlinespace" : "")
end
println("% standard errors of performances between ", round(minimum(allse), digits = 1), " and ", round(maximum(allse), digits = 1), ", median ", round(median(allse), digits = 1), "; repetitions ", count(x -> x[1] == settings[1], jobs))

println("\n% One change at a time")
settings, bs, jobs, out = deserialize(joinpath(here, "screen5-k1.jls")); nm = ["", "SAA", "Last demand", "Windowing", "Smoothing", "Kalman filter"]
grab(s, b) = stack([out[i][j_of(bs, b), :] for i in eachindex(jobs) if jobs[i][1] == s])
row(name, A, rivals, w11, w22) = (m = vec(mean(A, dims = 2)); (B, x1, s1) = lead(A, m, rivals, w11); (_, x2, s2) = lead(A, m, rivals, w22); nB = B == 9 ? "Smoothing" : nm[B];
        println(name, " & ", nB, " & ", @sprintf("%.1f & %.1f & %.1f & ", pc(m, B), pc(m, w11), pc(m, w22)), signed(x1, s1), " & ", signed(x2, s2), " \\\\"))
base = settings[1]; f(; k...) = only(s for s in settings if s == (; base..., k...))
row("Two modes, \$\\rho=4\$", grab(base, 4.0), 2:6, 7, 8)
row("Modes in the same range", grab(f(spacing = 0), 4.0), 2:6, 7, 8)
row("Mode repeats, chance 0.5", grab(f(stay = 0.5), 4.0), 2:6, 7, 8)
row("Mode repeats, chance 0.8", grab(f(stay = 0.8), 4.0), 2:6, 7, 8)
row("No movement", grab(f(ρ = 0), 4.0), 2:6, 7, 8)
row("Order between the modes", grab(base, 1.0), 2:6, 7, 8)
row("One mode", grab(f(probs = [1]), 4.0), 2:6, 7, 8)
row("Known mode shares", grab(base, 4.0), 9:9, 10, 11)
println("% repetitions ", count(x -> x[1] == base, jobs))

println("\n% WPF11 against WPF22")
settings, bs, jobs, out = deserialize(joinpath(here, "screen3-m1.jls"))
for s in settings
        A = stack([out[i][1, :] for i in eachindex(jobs) if jobs[i][1] == s]); m = vec(mean(A, dims = 2))
        println("\$$(length(s.probs))\$ & ", s.kind == :steady ? "steps \$\\rho=$(s.ρ)\$" : "jumps \$$(s.f)\$", " & ", join([@sprintf("%.1f", pc(m, k)) for k in 2:5], " & "), " & ", signed(100(m[4] / m[5] - 1), 100se(A[4, :] - A[5, :]) / m[5]), " \\\\")
end
println("% repetitions ", count(x -> x[1] == settings[1], jobs))
