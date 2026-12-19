using Random, Printf
include("../refine-functions.jl")
include("../sparse-WPF.jl")
Random.seed!(1)
cases = []
for r in 1:20000
        K = rand(1:30); v = sort(unique(round.(rand(K) .* 10, digits = rand(0:2)))); q = rand(length(v)); rand() < 0.3 && (q[rand(1:length(v))] = 0.0); q ./= sum(q)
        push!(cases, (v, q, rand() < 0.2 ? 0.0 : rand() * 2, rand() * 8))
end
same = all(W2_DRO_price(c...) === W2_DRO_price_fast(c...) for c in cases)
t0 = time(); for c in cases; W2_DRO_price(c...); end; t1 = time(); for c in cases; W2_DRO_price_fast(c...); end; t2 = time()
@printf("bit-identical on %d cases: %s; old %.1f µs, new %.2f µs per call\n", length(cases), same, 1e6 * (t1 - t0) / length(cases), 1e6 * (t2 - t1) / length(cases))
