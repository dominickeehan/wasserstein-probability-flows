using Distributed, Serialization, Statistics, Printf
tag, reps, seed0, file = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4]
addprocs(16; exeflags = "--threads=1"); @everywhere include(joinpath($(@__DIR__), "screen3-setup.jl"))
settings, bs = include(file); jobs = [(s, r) for r in 1:reps for s in settings]
el = @elapsed out = pmap(((s, r),) -> screen3(seed0 + r, s, bs), jobs)
serialize(joinpath(@__DIR__, "screen3-$tag.jls"), (settings, bs, jobs, out)); se(x) = std(x) / sqrt(length(x))
println("kind probs ρ f   b   Smo Kal W11 W22 (% of oracle) | W11 over W22 | best of Smo, Kal over best WPF")
for (j, b) in enumerate(bs), s in settings
        A = stack([out[i][j, :] for i in eachindex(jobs) if jobs[i][1] == s]); m = vec(mean(A, dims = 2)); B = argmin(m[2:3]) + 1; W = argmin(m[4:5]) + 3
        println(rpad("$(s.kind) $(join(s.probs, "/")) $(s.ρ) $(s.f)", 28), b, join([lpad(round(Int, 100m[1] / m[k]), 5) for k in 2:5]), @sprintf(" | %+5.1f±%.1f | %+5.1f±%.1f", 100(m[4] - m[5]) / m[5], 100se(A[4, :] - A[5, :]) / m[5], 100(m[B] - m[W]) / m[W], 100se(A[B, :] - A[W, :]) / m[W]))
end
println("done $tag ", round(el), " s"); rmprocs(workers())
