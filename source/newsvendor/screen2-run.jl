using Distributed, Serialization
# usage: julia screen2-run.jl tag reps first_seed settings_file
tag, reps, seed0, file = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4]
addprocs(parse(Int, get(ENV, "PROCS", "16")); exeflags = "--threads=1")
@everywhere include(joinpath($(@__DIR__), "screen2-setup.jl"))
settings, problems = include(file); jobs = [(s, r) for r in 1:reps for s in settings]
el = @elapsed out = pmap(((s, r),) -> screen2(seed0 + r, s, problems), jobs)
serialize(joinpath(@__DIR__, "screen2-$tag.jls"), (settings, problems, jobs, out)); println("done $tag ", round(el), " s"); rmprocs(workers())
