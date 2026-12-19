# Which premises and chains the Malaysian PriceCatcher files cover, and how often each premise reports each item.
using Parquet2, DataFrames, Statistics
folder = "temp/malaysia-prices/download"
premise = DataFrame(Parquet2.Dataset("$folder/lookup_premise.parquet")); println(names(premise), " ", size(premise)); println(first(premise, 3))
println(sort(combine(groupby(premise, :premise_type), nrow => :n), :n, rev = true))
month = DataFrame(Parquet2.Dataset("$folder/pricecatcher_2026-10.parquet")); println(names(month), " ", size(month)); println(first(month, 3))
m = innerjoin(month, premise, on = :premise_code)
m.chain = [uppercase(first(split(strip(string(p)), r"[\s\(\-]"), 1)[1]) for p in m.premise]
by = combine(groupby(m, [:premise_type, :chain]), nrow => :rows, :premise_code => (x -> length(unique(x))) => :premises, :item_code => (x -> length(unique(x))) => :items)
println(first(sort(by, :rows, rev = true), 30))
per = combine(groupby(m, [:premise_code, :item_code]), nrow => :obs, :date => (x -> length(unique(x))) => :days); println("observations per premise and item in the month: ", quantile(per.days, [0.1, 0.25, 0.5, 0.75, 0.9]))
