using Distributed, Serialization
tag, reps, seed0, file = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4]
addprocs(16; exeflags = "--threads=1"); @everywhere include(joinpath($(@__DIR__), "screen6-setup.jl"))
settings, bs = include(file); jobs = [(s, r) for r in 1:reps for s in settings]
el = @elapsed out = pmap(((s, r),) -> screen6(seed0 + r, s, bs), jobs)
serialize(joinpath(@__DIR__, "screen6-$tag.jls"), (settings, bs, jobs, out)); println("done $tag ", round(el), " s"); rmprocs(workers())
