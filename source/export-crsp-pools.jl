using Serialization, Dates

# Exports the CRSP pools of temp/portfolio-data/wrds/ to plain files in temp/crsp/ for the HPC
# scripts crsp-portfolio-sweep.jl and crsp-portfolio-scores.jl. Serialized Julia files may not open in
# an older Julia, so each pool's returns go in a raw Float64 file (rows × stocks, column major) with
# its dates and PERMNOs in text files. The CRSP data is licensed and stays out of git.
# julia source/export-crsp-pools.jl



mkpath("temp/crsp")
monthly = deserialize("temp/portfolio-data/wrds/monthly-pools.jls")
daily = deserialize("temp/portfolio-data/wrds/daily-pools.jls")
for pool in sort(collect(keys(monthly)))

        # Monthly returns pay the delisting return in a stock's last month and daily returns stop when
        # it leaves. Both are NaN once a stock has left.
        write("temp/crsp/$pool-permnos.txt", join(monthly[pool].permnos, "\n") * "\n")
        for (kind, data, dates) in (("monthly", monthly[pool], monthly[pool].months), ("daily", daily[pool], daily[pool].dates))
                write("temp/crsp/$pool-$kind-dates.txt", join(string.(dates), "\n") * "\n")
                write("temp/crsp/$pool-$kind-returns.bin", Matrix{Float64}(data.R))
        end
        println("$pool: $(length(monthly[pool].months)) months and $(length(daily[pool].dates)) days of $(length(monthly[pool].permnos)) stocks")

end
