using Serialization, Random

# Made-up weekly prices with two levels, a regular price and a deal at 70% of it, for weekly-roll-all.jl.
# The product is on deal in 40% of weeks. STICKY is the chance-based stickiness (0 = each week is a
# fresh draw, 0.9 = a side nearly always goes on). MOVES is the number of regular-price moves a
# year, each up or down by 5 to 15%. Saves one collection per cell.
mkpath("temp/bidding/simulated")
for sticky in (0.0, 0.4, 0.8), moves in (0.0, 1.0, 4.0)
        rng = MersenneTwister(round(Int, 1000 + 100 * sticky + moves)); collection = Pair{String, Vector{Float64}}[]
        for i in 1:60
                regular, low, v = 10.0, rand(rng) < 0.4, Float64[]
                for t in 1:200
                        rand(rng) < moves / 52 && (regular *= rand(rng) < 0.6 ? 1 + 0.05 + 0.1 * rand(rng) : 1 / (1 + 0.05 + 0.1 * rand(rng)))
                        rand(rng) > sticky && (low = rand(rng) < 0.4)
                        push!(v, round(low ? 0.7 * regular : regular, digits = 2))
                end
                push!(collection, "p$i" => v)
        end
        serialize("temp/bidding/simulated/prices-s$(round(Int, 10 * sticky))-m$(round(Int, moves)).jls", Dict(collection))
end
