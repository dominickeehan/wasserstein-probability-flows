using CSV

include("battery-firming-solar.jl")

# Trains and tests SAA, WPF11, WPF22, smoothing and windowing out of sample on firming a solar
# portfolio with a battery (see battery-firming-solar.jl), for three fast-growing solar fleets: the
# rooftop solar of South Australia, the national solar of France and the solar of California, in
# data/solar-output-*.csv (from download-solar-output.jl). Saves the results to
# data/train-and-test-battery-firming-solar.csv.
# Run as julia -t 18 source/train-and-test-battery-firming-solar.jl.



# Regions with the power (MW) and energy (MWh) of their battery. Every third day is a test day.
regions = [("South-Australia", 200, 400),
           ("France", 2000, 4000),
           ("California", 2000, 4000)]



results = []
for (region, power, energy) in regions

        file = CSV.File("data/solar-output-$region.csv")
        days = collect(file.Date)
        X = max.(reduce(hcat, [collect(Float64, getproperty(file, Symbol(hour))) for hour in 0:23]), 0.0)
        test_days, regrets = battery_firming_regrets(days, X, power, energy; day_step = 3)
        append!(results, tuned_results((region = region,), days, test_days, regrets))
end
CSV.write("data/train-and-test-battery-firming-solar.csv", results)
