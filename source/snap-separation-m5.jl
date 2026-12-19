using Serialization, Statistics, Printf, LinearAlgebra

# Measures how far SNAP days stand apart from other days in the M5 sales from prepare-m5.jl and
# prepare-m5-wisconsin.jl, the only demand mode with random membership that WPF could pick up in
# ex-post-m5-newsvendor.jl. Prints the SNAP shift against the noise of each department in each
# store, the share of SNAP days whose nearest same weekday is also a SNAP day for the department
# and item vectors, and the SNAP lift of the Wisconsin FOODS items. Run as
# julia source/snap-separation-m5.jl.



A = deserialize("temp/m5-data/m5-aggregates.jls")
W = deserialize("temp/m5-data/m5-wisconsin-foods.jls")
X, calendar = A.store_department, A.calendar
snap_of(store) = getproperty(calendar, Symbol("snap_" * store[1:2]))

# SNAP shift and noise standard deviation in log units over the last three years, leaving out
# Christmas and Thanksgiving. Sales are relative to the median of the same weekday in the 8 weeks
# around the day.
days = [t for t in 900:size(X, 1) - 28 if !(calendar.event[t] in ("Christmas", "Thanksgiving"))]
for department in ["FOODS_1", "FOODS_2", "FOODS_3", "HOUSEHOLD_1", "HOBBIES_1"]

        @printf("%-12s", department)
        for (s, store) in enumerate(A.stores)
                d = findfirst(==(department), A.departments)
                r = [log(X[t, s, d]) - median(log.(X[[t + 7k for k in -4:4 if k != 0], s, d])) for t in days]
                snap = snap_of(store)[days]
                @printf(" %s %+.2f/%.2f", store, mean(r[snap .== 1]) - mean(r[snap .== 0]), std(r[snap .== 0]))
        end
        println("   (SNAP shift / noise sd in log units)")
end



# Days from day 1000 on, leaving out Christmas and Thanksgiving, and relative demand, the
# log(1 + units) less its median over the 13 same weekdays before.
days = [t for t in 1000:size(X, 1) if !(calendar.event[t] in ("Christmas", "Thanksgiving"))]
relative(Y) = (L = log.(1 .+ Y); [t <= 91 ? 0.0 : L[t, d] - median(L[t - 91:7:t - 7, d]) for t in axes(Y, 1), d in axes(Y, 2)])

# Share of SNAP days whose nearest same weekday within a year in the norm p is also a SNAP day.
function nearest_is_snap(V, snap, p)

        hits, n = 0, 0
        for t in days
                if snap[t] == 0; continue; end
                neighbours = [u for u in t - 364:7:t + 364 if u != t && u in days]
                nearest = neighbours[argmin([norm(V[u, :] - V[t, :], p) for u in neighbours])]
                hits += snap[nearest]; n += 1
        end

        return hits / n
end

# Mean SNAP lift of the dimensions of V on these days.
function later_lift(V, snap)

        on, off = V[days[snap[days] .== 1], :], V[days[snap[days] .== 0], :]

        return mean((vec(mean(on, dims = 1)) - vec(mean(off, dims = 1))) ./ vec(std(V[days, :], dims = 1)))
end

# Department vectors of each store and the FOODS departments of each state.
for (label, departments) in [("store FOODS", 1:3), ("store departments", 1:7), ("store FOODS_2+3", 2:3)], (s, store) in enumerate(A.stores)
        @printf("%-18s %-5s nearest same weekday of a SNAP day is SNAP %.2f (chance %.2f)\n", label, store, nearest_is_snap(relative(X[:, s, departments]), snap_of(store), 1), mean(snap_of(store)[days]))
end
for state in ["CA", "TX", "WI"]
        V = relative(reshape(X[:, startswith.(A.stores, state), 1:3], size(X, 1), :))
        @printf("%-18s %-5s nearest same weekday of a SNAP day is SNAP %.2f (chance %.2f)\n", "state FOODS", state, nearest_is_snap(V, snap_of(state), 1), mean(snap_of(state)[days]))
end

# Wisconsin FOODS items with the largest SNAP lift on the first two years, against the FOODS
# departments and the 10 best sellers, with their lift on the later days.
snap = W.snap
for s in ["WI_1", "WI_2", "WI_3", "WI"]
        o = s == "WI" ? W.state : W.stores[s]
        keep = findall(>=(1.0), o.mean_units)
        order = keep[sortperm(o.lift[keep], rev = true)]
        @printf("%-5s %d items selling 1+ a day, lift median %.2f, top 10 %s\n", s, length(keep), median(o.lift[keep]), join([@sprintf("%.2f", o.lift[k]) for k in order[1:10]], " "))
        V = s == "WI" ? relative(reshape(X[:, startswith.(A.stores, "WI"), 1:3], size(X, 1), :)) : relative(X[:, findfirst(==(s), A.stores), 1:3])
        @printf("%-5s FOODS departments     nearest SNAP L1 %.2f L2 %.2f  later lift %.2f\n", s, nearest_is_snap(V, snap, 1), nearest_is_snap(V, snap, 2), later_lift(V, snap))
        for K in (5, 10, 20, 40)
                V = relative(o.sales[:, order[1:K]])
                @printf("%-5s top %2d SNAP items     nearest SNAP L1 %.2f L2 %.2f  later lift %.2f (early %.2f)\n", s, K, nearest_is_snap(V, snap, 1), nearest_is_snap(V, snap, 2), later_lift(V, snap), mean(o.lift[order[1:K]]))
        end
        V = relative(o.sales[:, keep[sortperm(o.mean_units[keep], rev = true)][1:10]])
        @printf("%-5s top 10 sellers        nearest SNAP L1 %.2f L2 %.2f  later lift %.2f\n", s, nearest_is_snap(V, snap, 1), nearest_is_snap(V, snap, 2), later_lift(V, snap))
end
