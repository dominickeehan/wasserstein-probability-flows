using Downloads, Dates, Statistics, Printf, CSV, JSON3

# Downloads the rooftop solar output of South Australia estimated by AEMO, the national solar output
# of France published by RTE, the solar output of California published by CAISO, the output of 26
# solar farms of Australia's National Electricity Market recorded by AEMO and the solar output of 29
# more fleets (four more regions of the National Electricity Market, the four German control areas,
# Great Britain, eight more European countries, the two Danish price areas, six balancing
# authorities of the United States, two Brazilian subsystems and two Japanese areas), and saves
# their hourly means to data/solar-output-*.csv for train-and-test-battery-firming-solar.jl,
# train-and-test-battery-firming-solar-farms.jl and train-and-test-daily-firming-solar-fleets.jl.
# Sources and licences are in data/solar-output-data-source.md. Run as
# julia source/download-solar-output.jl for every source, or name the sources, as in
# julia source/download-solar-output.jl California farms.



sources = isempty(ARGS) ? ["South-Australia", "France", "California", "farms", "Australia", "Germany", "Great-Britain", "Europe", "Denmark", "United-States", "Brazil", "Japan"] : ARGS

# Months of AEMO's ROOFTOP_PV_ACTUAL table. Its MEASUREMENT estimates for South Australia start in
# March 2018.
first_month = Date(2018, 3)
last_month = Date(2025, 12)
aemo = "https://nemweb.com.au"

# RTE's consolidated and definitive eco2mix data from the ODRÉ portal.
rte = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-cons-def/exports/csv?select=date_heure,solaire&delimiter=%2C"

# Days of CAISO's Today's Outlook history.
first_CAISO_day = Date(2018, 5, 1)
last_CAISO_day = Date(2025, 12, 31)

# Solar farms of the NEM registered at 20 MW or more before 2019 in AEMO's registration tables, with
# their regions. SMCSF1 (Sun Metals) is left out because it was offline for most of 2021. Months of
# AEMO's DISPATCH_UNIT_SCADA table.
farms = [("ROYALLA1", "NSW1"), ("NYNGAN1", "NSW1"), ("BROKENH1", "NSW1"), ("MOREESF1", "NSW1"), ("KSP1", "QLD1"), ("GRIFSF1", "NSW1"),
         ("PARSF1", "NSW1"), ("CLARESF1", "QLD1"), ("GANNSF1", "VIC1"), ("MANSLR1", "NSW1"), ("BNGSF1", "SA1"), ("WHITSF1", "QLD1"),
         ("HAMISF1", "QLD1"), ("RRSF1", "QLD1"), ("DDSF1", "QLD1"), ("BANN1", "VIC1"), ("CSPVPS1", "QLD1"), ("BNGSF2", "SA1"),
         ("WRSF1", "NSW1"), ("COLEASF1", "NSW1"), ("EMERASF1", "QLD1"), ("HAYMSF1", "QLD1"), ("DAYDSF1", "QLD1"), ("KARSF1", "VIC1"),
         ("WEMENSF1", "VIC1"), ("SRSF1", "QLD1")]
first_farm_month = Date(2015, 1)
last_farm_month = Date(2026, 10)

# Other rooftop solar regions of the National Electricity Market with the names of their files.
regions = ["NSW1" => "New-South-Wales", "QLD1" => "Queensland", "VIC1" => "Victoria", "TAS1" => "Tasmania"]

# German control areas with their columns in the time series of Open Power System Data (version
# 2019-06-05) and their first days. Amprion and TransnetBW start in 2014 as their earlier values
# have scrambled and absurd days. Ranges of hours (UTC) asked of SMARD's download manager, which
# gives at most ten years a request.
areas = [("50Hertz", "DE_50hertz", Date(2012, 1, 2)), ("Amprion", "DE_amprion", Date(2014, 1, 1)), ("TenneT", "DE_tennet", Date(2010, 1, 2)), ("TransnetBW", "DE_transnetbw", Date(2014, 1, 1))]
opsd = "https://data.open-power-system-data.org/time_series/2019-06-05/time_series_60min_singleindex.csv"
smard = "https://www.smard.de/nip-download-manager/nip/download/market-data"
smard_ranges = [(DateTime(2014, 12, 31, 23), DateTime(2021, 12, 31, 23)), (DateTime(2021, 12, 31, 23), DateTime(2026, 11, 30, 23))]

# Years of Sheffield Solar's PV_Live estimate for Great Britain and its last day.
pvlive = "https://api.pvlive.uk/pvlive/api/v4/gsp/0"
pvlive_years = 2013:2026
last_pvlive_day = Date(2026, 12, 1)

# European countries of the Energy-Charts API with their first and last days. Switzerland starts in
# 2016 as its 2015 values are a much smaller series, Bulgaria ends in May 2025 as its profile then
# slides an hour late and Greece ends in April 2026 for the same reason.
energy_charts = "https://api.energy-charts.info/public_power"
countries = [("be", "Belgium", Date(2015, 1, 1), Date(2026, 11, 30)), ("pt", "Portugal", Date(2015, 1, 1), Date(2026, 11, 30)), ("hu", "Hungary", Date(2019, 9, 23), Date(2026, 11, 30)),
             ("ch", "Switzerland", Date(2016, 1, 1), Date(2026, 11, 30)), ("cz", "Czechia", Date(2015, 1, 1), Date(2026, 11, 30)), ("ro", "Romania", Date(2015, 1, 1), Date(2026, 11, 30)),
             ("gr", "Greece", Date(2015, 1, 1), Date(2026, 4, 30)), ("bg", "Bulgaria", Date(2015, 1, 1), Date(2025, 5, 31))]

# Hours (UTC) of Energinet's settlement data for the two Danish price areas. Values from September
# 2026 are computed by a new method and still settling.
energinet = "https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement"
first_Danish_hour = DateTime(2014, 1, 1)
last_Danish_hour = DateTime(2026, 9, 1)

# Balancing authorities of EIA's six-month balance files with the names of their files and the hours
# of their standard times from UTC, and the last day kept.
eia = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
authorities = Dict("ERCO" => ("Texas", -6), "MISO" => ("Midcontinent", -5), "NEVP" => ("Nevada", -8), "PNM" => ("New-Mexico", -7), "ISNE" => ("New-England", -5), "PACE" => ("PacifiCorp-East", -7))
half_years = [(year, half) for year in 2018:2026 for half in ("Jan_Jun", "Jul_Dec") if (year, half) != (2018, "Jan_Jun")]
last_EIA_day = Date(2026, 12, 1)

# Brazilian subsystems with the names of their files. ONS's hourly energy balance is used to the end
# of 2022 and its hourly generation by plant from 2023 to November 2026. Brasilia clock time had
# daylight saving in these periods.
ons = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset"
subsystems = ["NE" => "Brazil-Northeast", "SE" => "Brazil-Southeast"]
first_Brazilian_day = Date(2017, 9, 1)
Brazilian_daylight_saving = [(DateTime(2017, 10, 15), DateTime(2018, 2, 18)), (DateTime(2018, 11, 4), DateTime(2019, 2, 17))]

# Area supply and demand files of the Kyushu and Chugoku network companies. Hourly files run to
# March 2024 (Kyushu's by quarter of the Japanese fiscal year, named by era year to 2018, and
# Chugoku's by fiscal year) and half-hourly files by month from April 2024 to November 2026.
kyushu = "https://www.kyuden.co.jp/td_area_jukyu"
chugoku = "https://www.energia.co.jp/nw"
Kyushu_quarters = ["$(year)_$(quarter)Q" for year in ["H28"; "H29"; "H30"; string.(2019:2023)] for quarter in 1:4]
Chugoku_years = 2016:2023
Japanese_months = Date(2024, 4):Month(1):Date(2026, 11)

# Hourly means of each day, keeping only the days whose count of values passes complete in every hour.
function hourly_means(sums, counts, complete)

        days = sort([day for day in keys(sums) if all(complete, counts[day])])

        return days, [sums[day] ./ counts[day] for day in days]
end

# Adds a value to the sum and count of its day and hour.
function add_value!(sums, counts, time, value)

        get!(sums, Date(time), zeros(24))[hour(time) + 1] += value
        get!(counts, Date(time), zeros(Int, 24))[hour(time) + 1] += 1
end

function save_hourly(file, days, profiles)

        open(file, "w") do io
                println(io, "Date,", join(0:23, ","))
                for (day, profile) in zip(days, profiles); println(io, day, ",", join(round.(profile, digits = 3), ",")); end

        end
end

# Saves the hourly means of a fleet's complete days from first_day to last_day.
function save_fleet(name, sums, counts, complete; first_day = Date(0), last_day = Date(9999))

        days, profiles = hourly_means(sums, counts, complete)
        keep = first_day .<= days .<= last_day
        save_hourly("data/solar-output-$name.csv", days[keep], profiles[keep])
        println("$name: $(sum(keep)) days from $(first(days[keep])) to $(last(days[keep]))")
end

# Links to the zips of an MMSDM table for one month.
function MMSDM_links(month, table)

        folder = "/Data_Archive/Wholesale_Electricity/MMSDM/$(year(month))/MMSDM_$(year(month))_$(@sprintf("%02d", Dates.month(month)))/MMSDM_Historical_Data_SQLLoader/DATA/"
        listing = String(take!(Downloads.download(aemo * folder, IOBuffer())))

        return unique(m.captures[1] for m in eachmatch(Regex("HREF=\"([^\"]*$(table)[^\"]*\\.zip)\"", "i"), listing))
end

# Rows of an MMSDM zip as dictionaries from its column names to its fields, passed to use.
function each_MMSDM_row(use, link)

        file = Downloads.download(aemo * link)
        header = String[]
        for line in eachline(`unzip -p $file`)
                fields = strip.(split(line, ","), '"')
                if fields[1] == "I"; header = fields; end
                if fields[1] == "D"; use(Dict(zip(header, fields))); end

        end
        rm(file)
end



# South Australian rooftop solar. Each half hour of AEMO's table is stamped at its end in market
# time (AEST), so a minute is taken off before assigning it to an hour.
if "South-Australia" in sources
        sums, counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
        for month in first_month:Month(1):last_month

                for link in MMSDM_links(month, "ROOFTOP_PV_ACTUAL")
                        each_MMSDM_row(link) do row
                                power = tryparse(Float64, row["POWER"])
                                (row["REGIONID"] == "SA1" && row["TYPE"] == "MEASUREMENT" && !isnothing(power)) || return
                                time = DateTime(row["INTERVAL_DATETIME"], dateformat"yyyy/mm/dd HH:MM:SS") - Minute(1)
                                get!(sums, Date(time), zeros(24))[hour(time) + 1] += power
                                get!(counts, Date(time), zeros(Int, 24))[hour(time) + 1] += 1
                        end

                end
                println("AEMO rooftop ", month)
        end
        days, profiles = hourly_means(sums, counts, ==(2))
        save_hourly("data/solar-output-South-Australia.csv", days, profiles)
        println("South Australia: $(length(days)) days from $(first(days)) to $(last(days))")
end



# French solar. RTE's values are stamped every 15 or 30 minutes in UTC and some are missing.
if "France" in sources
        sums, counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
        for line in eachline(Downloads.download(rte))
                fields = split(line, ",")
                value = tryparse(Float64, fields[end])
                time = tryparse(DateTime, replace(fields[1], "+00:00" => ""))
                (isnothing(value) || isnothing(time)) && continue
                get!(sums, Date(time), zeros(24))[hour(time) + 1] += value
                get!(counts, Date(time), zeros(Int, 24))[hour(time) + 1] += 1
        end
        days, profiles = hourly_means(sums, counts, >(0))
        save_hourly("data/solar-output-France.csv", days, profiles)
        println("France: $(length(days)) days from $(first(days)) to $(last(days))")
end



# Californian solar. CAISO's values are every 5 minutes in clock time, so in daylight saving time
# (second Sunday of March to first Sunday of November) they are moved an hour back to standard
# time. The values before 01:00 of those days then fall in the night of the day before and are
# dropped, and 23:00 standard time, a night hour, is set to zero.
if "California" in sources
        daylight_saving(day) = Date(year(day), 3, 8) + Day(mod(7 - dayofweek(Date(year(day), 3, 8)), 7)) < day < Date(year(day), 11, 1) + Day(mod(7 - dayofweek(Date(year(day), 11, 1)), 7))
        days = collect(first_CAISO_day:Day(1):last_CAISO_day)
        files = asyncmap(day -> String(take!(Downloads.download("https://www.caiso.com/outlook/history/$(Dates.format(day, "yyyymmdd"))/fuelsource.csv", IOBuffer()))), days; ntasks = 6)
        sums, counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
        for (day, text) in zip(days, files)

                lines = split(text, '\n')
                solar_column = findfirst(==("Solar"), strip.(split(lines[1], ",")))
                isnothing(solar_column) && continue
                S, N = zeros(24), zeros(Int, 24)
                for line in lines[2:end]
                        fields = split(line, ",")
                        length(fields) < solar_column && continue
                        value = tryparse(Float64, fields[solar_column])
                        isnothing(value) && continue
                        standard_hour = parse(Int, split(fields[1], ":")[1]) - (daylight_saving(day) ? 1 : 0)
                        standard_hour < 0 && continue
                        S[standard_hour + 1] += max(value, 0.0); N[standard_hour + 1] += 1
                end
                if daylight_saving(day) && N[24] == 0; N[24] = 1; end
                sums[day], counts[day] = S, N
        end
        days, profiles = hourly_means(sums, counts, >(0))
        save_hourly("data/solar-output-California.csv", days, profiles)
        println("California: $(length(days)) days from $(first(days)) to $(last(days))")
end



# Australian solar farms. Each 5-minute value of AEMO's table is stamped at the end of its interval
# in market time (AEST). Hours need at least 10 of their 12 values and days every hour.
if "farms" in sources
        duids = Set(first.(farms))
        sums, counts = Dict{Tuple{String, Date}, Vector{Float64}}(), Dict{Tuple{String, Date}, Vector{Int}}()
        for month in first_farm_month:Month(1):last_farm_month

                for link in MMSDM_links(month, "DISPATCH_UNIT_SCADA")
                        each_MMSDM_row(link) do row
                                row["DUID"] in duids || return
                                value = tryparse(Float64, row["SCADAVALUE"])
                                isnothing(value) && return
                                time = DateTime(row["SETTLEMENTDATE"], dateformat"yyyy/mm/dd HH:MM:SS") - Minute(1)
                                key = (row["DUID"], Date(time))
                                get!(sums, key, zeros(24))[hour(time) + 1] += max(value, 0.0)
                                get!(counts, key, zeros(Int, 24))[hour(time) + 1] += 1
                        end

                end
                println("AEMO SCADA ", month)
        end
        open("data/solar-output-farms.csv", "w") do io
                println(io, "DUID,Date,", join(0:23, ","))
                for key in sort([key for key in keys(sums) if all(>=(10), counts[key])])
                        println(io, key[1], ",", key[2], ",", join(round.(sums[key] ./ counts[key], digits = 3), ","))
                end

        end
        println("Farms: $(length(farms)) farms")
end



# Rooftop solar of the other regions of the National Electricity Market, as for South Australia.
# From November 2019 to August 2024 each monthly archive repeats the first day of the next month. A
# repeated half hour is counted once here. The South Australian file above counts it twice and so
# lacks the first day of those months.
if "Australia" in sources
        powers = Dict{Tuple{String, String}, Float64}()
        for month in first_month:Month(1):last_month

                for link in MMSDM_links(month, "ROOFTOP_PV_ACTUAL")
                        each_MMSDM_row(link) do row
                                power = tryparse(Float64, row["POWER"])
                                (row["REGIONID"] in first.(regions) && row["TYPE"] == "MEASUREMENT" && !isnothing(power)) || return
                                powers[(row["REGIONID"], row["INTERVAL_DATETIME"])] = power
                        end

                end
                println("AEMO rooftop ", month)
        end
        for (region, name) in regions

                region_sums, region_counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
                for ((row_region, stamp), power) in powers
                        if row_region == region; add_value!(region_sums, region_counts, DateTime(stamp, dateformat"yyyy/mm/dd HH:MM:SS") - Minute(1), power); end
                end
                save_fleet(name, region_sums, region_counts, ==(2))

        end
end



# German control areas. Open Power System Data's values are used to the end of 2014 and SMARD's
# from 2015, both hourly and stamped at the start of the hour in UTC, and the two agree hour by hour
# in 2015-2018. SMARD labels its hours in German clock time but lists every hour of the range asked
# for in order, so its row i is hour i of the range. A missing value is a dash.
if "Germany" in sources
        sums, counts = Dict(area => Dict{Date, Vector{Float64}}() for (area, _, _) in areas), Dict(area => Dict{Date, Vector{Int}}() for (area, _, _) in areas)
        opsd_lines = eachline(Downloads.download(opsd))
        opsd_header = split(first(opsd_lines), ",")
        opsd_columns = [findfirst(==(column * "_solar_generation_actual"), opsd_header) for (_, column, _) in areas]
        for line in opsd_lines

                fields = split(line, ",")
                time = DateTime(fields[1][1:19])
                for ((area, _, _), column) in zip(areas, opsd_columns)
                        value = tryparse(Float64, fields[column])
                        if time < DateTime(2015) && !isnothing(value); add_value!(sums[area], counts[area], time, value); end
                end

        end
        for (area, _, first_day) in areas

                for (from, to) in smard_ranges
                        request = """{"request_form":[{"format":"CSV","moduleIds":[1004068],"region":"$area","timestamp_from":$(round(Int, 1000 * datetime2unix(from))),"timestamp_to":$(round(Int, 1000 * datetime2unix(to))),"type":"discrete","language":"en","resolution":"hour"}]}"""
                        response = IOBuffer()
                        Downloads.request(smard; method = "POST", headers = ["Content-Type" => "application/json"], input = IOBuffer(request), output = response)
                        for (row, line) in enumerate(split(String(take!(response)), '\n')[2:end])
                                value = tryparse(Float64, replace(split(line, ";")[end], "," => ""))
                                time = from + Hour(row - 1)
                                if time >= DateTime(2015) && !isnothing(value); add_value!(sums[area], counts[area], time, value); end
                        end

                end
                save_fleet("Germany-$area", sums[area], counts[area], ==(1); first_day = first_day)
        end
end



# British solar. Sheffield Solar's half hours are stamped at their end in UTC, so a minute is taken
# off before assigning one to an hour.
if "Great-Britain" in sources
        sums, counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
        for year in pvlive_years

                rows = JSON3.read(take!(Downloads.download("$pvlive?start=$(year)-01-01T00:30:00Z&end=$(year + 1)-01-01T00:00:00Z", IOBuffer()))).data
                for row in rows; if !isnothing(row[3]); add_value!(sums, counts, DateTime(row[2][1:19]) - Minute(1), row[3]); end; end
                println("PV_Live ", year)
        end
        save_fleet("Great-Britain", sums, counts, ==(2); last_day = last_pvlive_day)
end



# European countries from Energy-Charts, which republishes the data of the ENTSO-E Transparency
# Platform. Values are every hour, half hour or quarter hour depending on the country and year,
# stamped at their start in UTC, and an hour needs every value of its resolution. The API allows
# about two requests a minute.
if "Europe" in sources
        for (code, name, first_day, last_day) in countries

                data = JSON3.read(take!(Downloads.download("$energy_charts?country=$code&start=2015-01-01T00:00Z&end=2026-11-30T23:59Z", IOBuffer())))
                solar = only(series.data for series in data.production_types if series.name == "Solar")
                values_of = Dict{DateTime, Vector{Tuple{Int, Any}}}()
                for (seconds, value) in zip(data.unix_seconds, solar); push!(get!(values_of, unix2datetime(seconds - seconds % 3600), []), (seconds % 3600, value)); end

                country_sums, country_counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
                for (time, values) in values_of
                        complete = sort(first.(values)) in ([0], [0, 1800], [0, 900, 1800, 2700]) && !any(isnothing, last.(values))
                        if complete; add_value!(country_sums, country_counts, time, mean(last.(values))); end
                end
                save_fleet(name, country_sums, country_counts, ==(1); first_day = first_day, last_day = last_day)
                sleep(35)
        end
end



# Danish price areas, West Denmark (DK1) and East Denmark (DK2). Energinet's hourly settlement
# values are stamped at the start of the hour in UTC and split solar output into three plant sizes
# and self-consumption. Until 2020 all of it is under self-consumption, so the four are summed.
if "Denmark" in sources
        solar_columns = [:SolarPowerLt10kW_MWh, :SolarPowerGe10Lt40kW_MWh, :SolarPowerGe40kW_MWh, :SolarPowerSelfConMWh]
        query = "start=$(Dates.format(first_Danish_hour, "yyyy-mm-ddTHH:MM"))&end=$(Dates.format(last_Danish_hour, "yyyy-mm-ddTHH:MM"))&timezone=UTC&columns=HourUTC,PriceArea,$(join(solar_columns, ","))&limit=0"
        records = JSON3.read(take!(Downloads.download("$energinet?$query", IOBuffer()))).records
        for (area, name) in ["DK1" => "Denmark-West", "DK2" => "Denmark-East"]

                area_sums, area_counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
                for record in records
                        values = [record[column] for column in solar_columns]
                        if record.PriceArea == area && !any(isnothing, values); add_value!(area_sums, area_counts, DateTime(record.HourUTC), sum(values)); end
                end
                save_fleet(name, area_sums, area_counts, ==(1))

        end
end



# Balancing authorities of the United States. EIA's hourly values are stamped at the end of the hour
# in UTC and are moved to the standard time of the authority. The reported net generation from solar
# is used, which from July 2024 is the column of solar without integrated battery storage.
if "United-States" in sources
        sums, counts = Dict(authority => Dict{Date, Vector{Float64}}() for authority in keys(authorities)), Dict(authority => Dict{Date, Vector{Int}}() for authority in keys(authorities))
        for (year, half) in half_years

                file = Downloads.download("$eia/EIA930_BALANCE_$(year)_$half.csv")
                for row in CSV.File(file; types = String, normalizenames = false)
                        authority = row[Symbol("Balancing Authority")]
                        haskey(authorities, authority) || continue
                        solar = hasproperty(row, Symbol("Net Generation (MW) from Solar")) ? row[Symbol("Net Generation (MW) from Solar")] : row[Symbol("Net Generation (MW) from Solar without Integrated Battery Storage")]
                        value = ismissing(solar) ? nothing : tryparse(Float64, replace(solar, "," => ""))
                        time = DateTime(row[Symbol("UTC Time at End of Hour")], dateformat"mm/dd/yyyy II:MM:SS p") + Hour(authorities[authority][2] - 1)
                        if !isnothing(value); add_value!(sums[authority], counts[authority], time, value); end
                end
                rm(file)
                println("EIA-930 ", year, " ", half)

        end
        for (authority, (name, _)) in authorities; save_fleet(name, sums[authority], counts[authority], >(0); first_day = Date(2018, 7, 1), last_day = last_EIA_day); end
end



# Brazilian subsystems, centrally dispatched solar plants only. From 29 April 2023 the energy
# balance also counts ONS's estimate of distributed generation, which the plant files keep in
# separate rows (Pequenas Usinas (MMGD)), so the balance is used to the end of 2022 and the sum of
# the other photovoltaic plants from 2023. Hours are stamped at their start in Brasilia clock time,
# and an hour is taken off in the daylight saving periods to keep UTC-3 all year.
if "Brazil" in sources
        sums, counts = Dict(subsystem => Dict{Date, Vector{Float64}}() for (subsystem, _) in subsystems), Dict(subsystem => Dict{Date, Vector{Int}}() for (subsystem, _) in subsystems)
        for year in 2017:2022

                lines = eachline(Downloads.download("$ons/balanco_energia_subsistema_ho/BALANCO_ENERGIA_SUBSISTEMA_$year.csv"))
                header = split(strip(first(lines), '\ufeff'), ";")
                subsystem_column, time_column, solar_column = findfirst(==("id_subsistema"), header), findfirst(==("din_instante"), header), findfirst(==("val_gersolar"), header)
                for line in lines
                        fields = split(line, ";")
                        value = tryparse(Float64, fields[solar_column])
                        (haskey(sums, strip(fields[subsystem_column])) && !isnothing(value)) || continue
                        time = DateTime(fields[time_column], dateformat"yyyy-mm-dd HH:MM:SS")
                        if any(from <= time < to for (from, to) in Brazilian_daylight_saving); time -= Hour(1); end
                        add_value!(sums[strip(fields[subsystem_column])], counts[strip(fields[subsystem_column])], time, value)
                end

        end
        for month in Date(2023, 1):Month(1):Date(2026, 11)

                # Plant output of each hour summed over the plants of a subsystem.
                output = Dict(subsystem => Dict{DateTime, Float64}() for (subsystem, _) in subsystems)
                file = Downloads.download("$ons/geracao_usina_2_ho/GERACAO_USINA-2_$(Dates.format(month, "yyyy_mm")).csv")
                for line in eachline(file)
                        fields = split(line, ";")
                        (length(fields) >= 12 && fields[7] == "FOTOVOLTAICA" && fields[6] != "Pequenas Usinas (MMGD)" && haskey(output, strip(fields[2]))) || continue
                        value = tryparse(Float64, fields[12])
                        if !isnothing(value); time = DateTime(fields[1], dateformat"yyyy-mm-dd HH:MM:SS"); output[strip(fields[2])][time] = get(output[strip(fields[2])], time, 0.0) + value; end
                end
                rm(file)
                for (subsystem, _) in subsystems, (time, value) in output[subsystem]; add_value!(sums[subsystem], counts[subsystem], time, value); end
                println("ONS plants ", month)

        end
        for (subsystem, name) in subsystems; save_fleet(name, sums[subsystem], counts[subsystem], ==(1); first_day = first_Brazilian_day); end
end



# Japanese areas, solar output after curtailment in Japan standard time. The files are in Shift JIS
# and are converted by iconv. Hourly values are stamped at the start of the hour and counted twice
# to match the two half hours of the later files. Kyushu's half hours are stamped at their end, so a
# minute is taken off, and Chugoku's at their start.
if "Japan" in sources
        # Fields of a line whose fields may be quoted and then hold commas.
        function fields_of(line)

                fields, field, quoted = String[], IOBuffer(), false
                for character in line
                        if character == '"'; quoted = !quoted; elseif character == ',' && !quoted; push!(fields, String(take!(field))); else; print(field, character); end
                end

                return push!(fields, String(take!(field)))
        end
        rows_of(link) = [fields_of(line) for line in eachline(pipeline(`iconv -f CP932 -t UTF-8 $(Downloads.download(link))`))]

        # Half-hourly files of a month, with the column of solar output named in their header row.
        function add_half_hours!(sums, counts, link, minutes_off)

                rows = rows_of(link)
                head = findfirst(row -> row[1] == "DATE", rows)
                solar_column = findfirst(==("太陽光発電実績"), rows[head])
                for row in rows[(head + 1):end]
                        (length(row) >= solar_column && row[1] != "") || continue
                        value = tryparse(Float64, replace(row[solar_column], "," => ""))
                        clock = parse.(Int, split(row[2], ":")[1:2])
                        day = occursin("/", row[1]) ? Date(row[1], dateformat"y/m/d") : Date(row[1], dateformat"yyyymmdd")
                        time = DateTime(day) + Hour(clock[1]) + Minute(clock[2]) - Minute(minutes_off)
                        if !isnothing(value); add_value!(sums, counts, time, value); end
                end
        end

        sums, counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
        for quarter in Kyushu_quarters

                # Column labels are split over the row of the DATE_TIME label and the row above it.
                rows = rows_of("$kyushu/csv_area_jyukyu_jisseki/area_jyukyu_jisseki_$quarter.csv")
                head = findfirst(row -> row[1] == "DATE_TIME", rows)
                solar_column = findfirst(label -> occursin("太陽光", label) && occursin("実績", label), rows[head - 1] .* rows[head])
                for row in rows[(head + 1):end]
                        (length(row) >= solar_column && row[1] != "") || continue
                        value = tryparse(Float64, replace(row[solar_column], "," => ""))
                        if !isnothing(value); for _ in 1:2; add_value!(sums, counts, DateTime(row[1], dateformat"y/m/d H:M"), value); end; end
                end

        end
        for month in Japanese_months; add_half_hours!(sums, counts, "$kyushu/csv/eria_jukyu_$(Dates.format(month, "yyyymm"))_09.csv", 1); end
        save_fleet("Kyushu", sums, counts, ==(2))

        sums, counts = Dict{Date, Vector{Float64}}(), Dict{Date, Vector{Int}}()
        for year in Chugoku_years

                rows = rows_of("$chugoku/service/retailer/data/area/csv/kako-$year.csv")
                head = findfirst(row -> row[1] == "DATE", rows)
                solar_column = findfirst(==("太陽光(実績)"), rows[head])
                for row in rows[(head + 1):end]
                        (length(row) >= solar_column && row[1] != "") || continue
                        value = tryparse(Float64, replace(row[solar_column], "," => ""))
                        if !isnothing(value); for _ in 1:2; add_value!(sums, counts, DateTime(row[1] * " " * row[2], dateformat"y/m/d H:M"), value); end; end
                end

        end
        for month in Japanese_months; add_half_hours!(sums, counts, "$chugoku/jukyuu/sys/eria_jukyu_$(Dates.format(month, "yyyymm"))_07.csv", 0); end
        save_fleet("Chugoku", sums, counts, ==(2))
end
