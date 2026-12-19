using Downloads, CSV, Statistics, Printf

# Downloads the yearly crop yields of the French départements from 1900 to 2018 digitized by
# Schauberger et al. and of the Canadian provinces from 1908 published by Statistics Canada, and
# saves them to data/crop-yields-France.csv and data/crop-yields-Canada.csv for
# train-and-test-crop-yields.jl. Sources and licences are in data/crop-yields-data-source.md. Run as
# julia source/download-crop-yields.jl.



# Archive of Schauberger et al. on GFZ Data Services and its raw files of eight crops. The raw files
# keep the yields that the filtered files drop as outliers.
france = "https://datapub.gfz.de/download/10.5880.PIK.2021.001najvndf/2021-001_Schauberger-et-al_Data.zip"
french_folder = "2021-001_Schauberger-et-al_Data/2021-001_Schauberger-et-al_Data_RAW"
french_crops = ["wheat" => "wheat_total", "barley" => "barley_total", "oats" => "oats_total", "maize" => "maize_total",
                "rapeseed" => "rape_total", "sugar-beet" => "sugarbeet_total", "potatoes" => "potatoes_total", "wine" => "wine_total"]

# Statistics Canada table 32-10-0359-01 with its names of the same crops and the ten provinces. The
# table also has sums over Canada and over groups of provinces, which are left out.
canada = "https://www150.statcan.gc.ca/n1/tbl/csv/32100359-eng.zip"
canadian_crops = Dict("Wheat, all" => "wheat", "Barley" => "barley", "Oats" => "oats", "Rye, all" => "rye", "Corn for grain" => "maize",
                      "Canola (rapeseed)" => "rapeseed", "Flaxseed" => "flaxseed", "Soybeans" => "soybeans", "Sugar beets" => "sugar-beet")
provinces = ["Newfoundland and Labrador", "Prince Edward Island", "Nova Scotia", "New Brunswick", "Quebec", "Ontario", "Manitoba", "Saskatchewan", "Alberta", "British Columbia"]



# Yields of the French départements in tonnes per hectare (hectolitres per hectare for wine),
# leaving out years without a yield.
file = Downloads.download(france)
rows = []
for (crop, name) in french_crops
        table = CSV.File(read(`unzip -p $file $french_folder/$(name)_data_1900-2018_RAW.txt`); delim = ';', missingstring = "NA")
        for row in table; if !ismissing(row.yield) && row.yield > 0; push!(rows, (crop = crop, region = replace(row.department, "_" => "-"), year = row.year, yield = Float64(row.yield))); end; end
end
sort!(rows, by = row -> (row.crop, row.region, row.year))
CSV.write("data/crop-yields-France.csv", rows)
@printf("France: %d yields of %d series\n", length(rows), length(unique((row.crop, row.region) for row in rows)))

# Yields of the Canadian provinces in tonnes per hectare.
file = Downloads.download(canada)
table = CSV.File(read(`unzip -p $file 32100359.csv`); normalizenames = true, stringtype = String, select = [:REF_DATE, :GEO, :Harvest_disposition, :Type_of_crop, :VALUE])
rows = []
for row in table
        if row.Harvest_disposition != "Average yield (kilograms per hectare)" || !haskey(canadian_crops, row.Type_of_crop) || !(row.GEO in provinces) || ismissing(row.VALUE) || row.VALUE <= 0; continue; end
        push!(rows, (crop = canadian_crops[row.Type_of_crop], region = replace(row.GEO, " " => "-"), year = row.REF_DATE, yield = row.VALUE / 1000))
end
sort!(rows, by = row -> (row.crop, row.region, row.year))
CSV.write("data/crop-yields-Canada.csv", rows)
@printf("Canada: %d yields of %d series\n", length(rows), length(unique((row.crop, row.region) for row in rows)))
