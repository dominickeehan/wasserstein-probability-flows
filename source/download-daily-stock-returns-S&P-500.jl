using Downloads, JSON3, Dates, CSV, Statistics

# Downloads daily closing prices from Yahoo Finance for the survivors of the January 2014 S&P 500 in
# data/sp500-2014-survivor-audit.csv. Saves the daily returns from 2014 to 2025 of every stock with
# complete and sound prices to data/daily-stock-returns-S&P-500-2014-survivors.csv for
# train-and-test-daily-stock-returns.jl.



first_date = Date(2014, 1, 1)
last_date = Date(2025, 12, 31)

# Stocks of the January 2014 S&P 500 with a complete monthly history from 2014 to 2023, labelled by
# their 2014 tickers and downloaded by the tickers Yahoo now stores them under. Yahoo writes share
# classes with a hyphen, such as BRK-B for BRK.B.
audit = CSV.File("data/sp500-2014-survivor-audit.csv")
stocks = [(String(row.Ticker2014), replace(String(row.YahooPriceTicker), "." => "-")) for row in audit if row.Included == "yes"]



# Closing price adjusted for splits and the closing price also adjusted for dividends on each trading
# day between first_date and last_date. Tries again after a pause if Yahoo refuses the request.
function closing_prices(yahoo_ticker)

        period_start = round(Int, datetime2unix(DateTime(first_date)))
        period_end = round(Int, datetime2unix(DateTime(last_date + Day(1))))
        url = "https://query2.finance.yahoo.com/v8/finance/chart/$yahoo_ticker?period1=$period_start&period2=$period_end&interval=1d&events=history&includeAdjustedClose=true"

        for attempt in 1:3
                try
                        response = JSON3.read(String(take!(Downloads.download(url, IOBuffer(); headers = ["User-Agent" => "Mozilla/5.0"]))))
                        result = response.chart.result[1]
                        dates = Date.(unix2datetime.(result.timestamp))
                        closes, adjusted_closes = result.indicators.quote[1].close, result.indicators.adjclose[1].adjclose
                        return Dict(dates[t] => (Float64(closes[t]), Float64(adjusted_closes[t])) for t in eachindex(dates)
                                    if !isnothing(closes[t]) && !isnothing(adjusted_closes[t]) && closes[t] > 0 && adjusted_closes[t] > 0)
                catch
                        sleep(5 * attempt)
                end

        end

        return Dict{Date, Tuple{Float64, Float64}}()
end

# Prices of every stock, downloaded one at a time to stay within Yahoo's rate limit.
prices = Dict{String, Dict{Date, Tuple{Float64, Float64}}}()
for (ticker, yahoo_ticker) in stocks
        prices[ticker] = closing_prices(yahoo_ticker)
        sleep(0.2)
end

# Trading days are the days on which most stocks have a price.
all_dates = sort(unique(vcat(collect.(keys.(values(prices)))...)))
trading_days = [date for date in all_dates if count(haskey(prices[ticker], date) for (ticker, _) in stocks) > length(stocks) / 2]
returns(ticker, k) = [prices[ticker][trading_days[t]][k] / prices[ticker][trading_days[t - 1]][k] - 1 for t in 2:length(trading_days)]

# Keep the stocks with a price on every trading day. Drop those with stale prices, which do not change
# on more than 5% of days, and those whose dividend adjustment creates a daily return over 20% in size
# that the closing prices adjusted only for splits do not show. Yahoo counts some spin-offs twice, as a
# split and as a dividend, which gives Danaher a false 61% return when it spun off Fortive in July
# 2016 where its closing price rose 3.6%.
complete_stocks = [ticker for (ticker, _) in stocks if all(haskey(prices[ticker], date) for date in trading_days)]
stale_stocks = [ticker for ticker in complete_stocks if mean(returns(ticker, 2) .== 0) > 0.05]
distribution_stocks = [ticker for ticker in complete_stocks if any(abs.(returns(ticker, 2)) .> 0.2 .&& abs.(returns(ticker, 2) - returns(ticker, 1)) .> 0.2)]
kept_stocks = setdiff(complete_stocks, stale_stocks, distribution_stocks)
println("$(length(complete_stocks)) of $(length(stocks)) stocks have a price on all $(length(trading_days)) trading days. Missing prices: ", join(setdiff(first.(stocks), complete_stocks), ", "))
println("Stale prices: ", join(stale_stocks, ", "), ". False returns from dividend adjustments: ", join(distribution_stocks, ", "), ". Kept $(length(kept_stocks)) stocks.")

# Daily returns adjusted_close[t] / adjusted_close[t - 1] - 1 of every kept stock.
columns = Pair{Symbol, Vector}[:Date => trading_days[2:end]]
for ticker in kept_stocks; push!(columns, Symbol(ticker) => returns(ticker, 2)); end
CSV.write("data/daily-stock-returns-S&P-500-2014-survivors.csv", (; columns...))
