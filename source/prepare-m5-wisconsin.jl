using CSV, Serialization, Statistics

# Saves the daily unit sales of every FOODS item in the three Wisconsin stores from download-m5.jl,
# with each item's SNAP lift, for the wi-snap-items groupings of ex-post-m5-newsvendor.jl. The lift
# is measured on the first two years only (days 92 to 730, before the first target). It is the mean
# of log(1 + units) less its median over the 13 same weekdays before, on SNAP days less on other
# days, over the pooled standard deviation of that relative demand (an effect size). Saves
# temp/m5-data/m5-wisconsin-foods.jls with store => (names, departments, sales days × items, mean
# daily units, SNAP lift) and the same for the state totals of each item over the three stores.
# Run as julia source/prepare-m5-wisconsin.jl.



# Unit sales of the Wisconsin FOODS items, days 1 to 1941 from the training file and the last 28
# days from the test file.
train = CSV.File("temp/m5-data/raw/sales_train_evaluation.csv")
test = CSV.File("temp/m5-data/raw/sales_test_evaluation.csv")
store_ids, department_ids, item_ids = String.(train.store_id), String.(train.dept_id), String.(train.item_id)
rows = findall(r -> startswith(store_ids[r], "WI") && startswith(department_ids[r], "FOODS"), eachindex(store_ids))
day_columns(file) = [name for name in propertynames(file) if startswith(String(name), "d_")]
S = hcat(reduce(hcat, [collect(Float64, getproperty(train, c))[rows] for c in day_columns(train)]),
         reduce(hcat, [collect(Float64, getproperty(test, c))[rows] for c in day_columns(test)]))
@assert collect(train.item_id)[rows] == collect(test.item_id)[rows]

# Wisconsin SNAP days and the days the lift is measured on, leaving out Christmas.
c = CSV.File("temp/m5-data/raw/calendar.csv")
snap = collect(c.snap_WI)
christmas = findall(e -> !ismissing(e) && e == "Christmas", collect(c.event_name_1))
fit_days = [t for t in 92:730 if !(t in christmas)]

# SNAP lift of one daily series y.
function lift(y)

        L = log.(1 .+ y)
        relative = [L[t] - median(L[t - 91:7:t - 7]) for t in fit_days]
        on, off = relative[snap[fit_days] .== 1], relative[snap[fit_days] .== 0]
        spread = sqrt((var(on) * (length(on) - 1) + var(off) * (length(off) - 1)) / (length(relative) - 2))

        return spread > 0 ? (mean(on) - mean(off)) / spread : 0.0
end

# Items of each store, then the state totals of each item.
stores = Dict{String, Any}()
for s in ["WI_1", "WI_2", "WI_3"]
        r = findall(==(s), store_ids[rows])
        X = Matrix(S[r, :]')
        stores[s] = (names = item_ids[rows][r], departments = department_ids[rows][r], sales = X,
                     mean_units = vec(mean(X[1:730, :], dims = 1)), lift = [lift(X[:, k]) for k in axes(X, 2)])
end
names = sort(unique(item_ids[rows]))
state_sales = reduce(hcat, [sum(stores[s].sales[:, findfirst(==(n), stores[s].names)] for s in keys(stores)) for n in names])
state = (names = names, departments = [split(n, "_")[1] * "_" * split(n, "_")[2] for n in names], sales = state_sales,
         mean_units = vec(mean(state_sales[1:730, :], dims = 1)), lift = [lift(state_sales[:, k]) for k in axes(state_sales, 2)])

serialize("temp/m5-data/m5-wisconsin-foods.jls", (stores = stores, state = state, snap = snap, christmas = christmas))
println("$(length(rows)) Wisconsin FOODS item-store series, $(size(S, 2)) days")
