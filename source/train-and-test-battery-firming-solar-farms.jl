using CSV

include("battery-firming-solar.jl")

# Trains and tests SAA, WPF11, WPF22, smoothing and windowing out of sample on firming a solar farm
# with a battery (see battery-firming-solar.jl), for the 26 solar farms of Australia's National
# Electricity Market in data/solar-output-farms.csv (from download-solar-output.jl), many of them
# increasingly curtailed. Each farm is run on its output and on its output rescaled to its capacity
# on the day of the decision. Saves the results to data/train-and-test-battery-firming-solar-farms.csv
# after every farm.
# Run as julia -t 18 source/train-and-test-battery-firming-solar-farms.jl.



# Latitudes (degrees) of the regions for the clear-sky energy of the rescaling.
latitudes = Dict("NSW1" => -33.0, "QLD1" => -24.0, "VIC1" => -35.5, "SA1" => -33.0)
regions = Dict("ROYALLA1" => "NSW1", "NYNGAN1" => "NSW1", "BROKENH1" => "NSW1", "MOREESF1" => "NSW1", "KSP1" => "QLD1", "GRIFSF1" => "NSW1",
               "PARSF1" => "NSW1", "CLARESF1" => "QLD1", "GANNSF1" => "VIC1", "MANSLR1" => "NSW1", "BNGSF1" => "SA1", "WHITSF1" => "QLD1",
               "HAMISF1" => "QLD1", "RRSF1" => "QLD1", "DDSF1" => "QLD1", "BANN1" => "VIC1", "CSPVPS1" => "QLD1", "BNGSF2" => "SA1",
               "WRSF1" => "NSW1", "COLEASF1" => "NSW1", "EMERASF1" => "QLD1", "HAYMSF1" => "QLD1", "DAYDSF1" => "QLD1", "KARSF1" => "VIC1",
               "WEMENSF1" => "VIC1", "SRSF1" => "QLD1")

# Output per unit of each farm's 99.5th percentile hourly output, with a battery of 0.2 of it for
# 2 hours. Every fifteenth day is a test day.
power, energy = 0.2, 0.4
day_step = 15



file = CSV.File("data/solar-output-farms.csv")
duids = String.(file.DUID)
all_days = collect(file.Date)
all_X = max.(reduce(hcat, [collect(Float64, getproperty(file, Symbol(hour))) for hour in 0:23]), 0.0)
results = []
for duid in sort(unique(duids))

        # Output per unit from the first month whose 95th percentile hourly output reaches 90% of full
        # output, so that the commissioning ramp is left out.
        rows = findall(==(duid), duids)
        days, X = all_days[rows], all_X[rows, :]
        X = min.(X ./ quantile(vec(X), 0.995), 1.2)
        months = unique(firstdayofmonth.(days))
        start = months[findfirst(month -> quantile(vec(X[firstdayofmonth.(days) .== month, :]), 0.95) >= 0.9, months)]
        days, X = days[days .>= start], X[days .>= start, :]

        for rescaled in (false, true)
                test_days, regrets = battery_firming_regrets(days, X, power, energy; day_step = day_step, latitude = rescaled ? latitudes[regions[duid]] : nothing)
                append!(results, tuned_results((farm = duid, rescaled = rescaled), days, test_days, regrets))

        end
        CSV.write("data/train-and-test-battery-firming-solar-farms.csv", results)
end
