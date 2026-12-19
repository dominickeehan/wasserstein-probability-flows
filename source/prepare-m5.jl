using CSV, Serialization

# Aggregates the M5 sales from download-m5.jl for ex-post-m5-newsvendor.jl. The sales are daily
# Walmart unit sales in 10 stores in CA, TX and WI from 2011-01-29 to 2016-06-19 (1969 days). Saves
# temp/m5-data/m5-aggregates.jls with
#       store_department   days × 10 stores × 7 departments of unit sales
#       items              store => (names, days × 20 matrix) of the store's 20 best-selling items
#       calendar           date, weekday, SNAP flags by state, event names
# Run as julia source/prepare-m5.jl.



# Unit sales of every item in every store, days 1 to 1941 from the training file and the last 28
# days from the test file.
train = CSV.File("temp/m5-data/raw/sales_train_evaluation.csv")
test = CSV.File("temp/m5-data/raw/sales_test_evaluation.csv")
day_columns(file) = [name for name in propertynames(file) if startswith(String(name), "d_")]
S = hcat(reduce(hcat, [collect(Float64, getproperty(train, c)) for c in day_columns(train)]),
         reduce(hcat, [collect(Float64, getproperty(test, c)) for c in day_columns(test)]))
@assert collect(train.item_id) == collect(test.item_id) && collect(train.store_id) == collect(test.store_id)
store_ids, department_ids, item_ids = String.(train.store_id), String.(train.dept_id), String.(train.item_id)
stores, departments = sort(unique(store_ids)), sort(unique(department_ids))

# Department totals of each store.
days = size(S, 2)
store_department = zeros(days, length(stores), length(departments))
for (r, (s, d)) in enumerate(zip(store_ids, department_ids))
        store_department[:, findfirst(==(s), stores), findfirst(==(d), departments)] .+= S[r, :]
end

# Sales of each store's 20 best-selling items over the whole period.
items = Dict{String, Any}()
for s in stores
        rows = findall(==(s), store_ids)
        top = rows[sortperm(vec(sum(S[rows, :], dims = 2)), rev = true)[1:20]]
        items[s] = (names = item_ids[top], sales = Matrix(S[top, :]'))
end

# Calendar with dates kept as strings so the file reads back without Dates.
c = CSV.File("temp/m5-data/raw/calendar.csv")
calendar = (date = string.(c.date), weekday = String.(c.weekday), snap_CA = collect(c.snap_CA), snap_TX = collect(c.snap_TX), snap_WI = collect(c.snap_WI),
            event = [ismissing(e) ? "" : String(e) for e in c.event_name_1])
@assert length(calendar.date) == days

serialize("temp/m5-data/m5-aggregates.jls", (stores = stores, departments = departments, store_department = store_department, items = items, calendar = calendar))
println("$days days, $(length(stores)) stores, $(length(departments)) departments, $(size(S, 1)) item-store series")
