using CSV, Dates

# Daily, weekly and monthly returns of the stocks in data/daily-stock-returns-S&P-500-2014-survivors.csv
# for compute-stock-episode-losses.jl and tune-and-test-stock-episodes.jl. Weekly and monthly returns
# compound the daily returns of each calendar week and month.



data = CSV.File("data/daily-stock-returns-S&P-500-2014-survivors.csv")
tickers = propertynames(data)[2:end]
daily_dates = Date.(data.Date)
daily_returns = reduce(hcat, [collect(Float64, getproperty(data, ticker)) for ticker in tickers])

# Returns compounded over the days of each period, given by the first day of its week or month, and
# dated by the last trading day of the period.
function compound(first_day_of_period)

        period_of_day = first_day_of_period.(daily_dates)
        periods = unique(period_of_day)
        returns = reduce(vcat, [prod(1 .+ daily_returns[period_of_day .== period, :], dims = 1) .- 1 for period in periods])
        dates = [maximum(daily_dates[period_of_day .== period]) for period in periods]

        return dates, returns
end

frequencies = Dict("daily" => (daily_dates, daily_returns),
                   "weekly" => compound(firstdayofweek),
                   "monthly" => compound(firstdayofmonth))
