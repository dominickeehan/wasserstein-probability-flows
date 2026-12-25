# Daily prices of every fuel at every petrol station in Western Australia from the monthly FuelWatch
# files (FuelWatchRetail-MM-YYYY.csv, one row per station, fuel and day, in cents per litre). A
# station's price is fixed for the day. Keeps the DAYS days up to the last day in the files. As at
# the supermarkets, an item (a fuel at a station) needs a price in the first and the last four days
# and on at least 90% of the days, and a day with no price takes the last price.
# python3 -I build-fuelwatch-prices.py FOLDER DAYS out.tsv
import csv, datetime, os, sys
folder, days, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
series = {}
for name in sorted(os.listdir(folder)):
    if not name.endswith(".csv"): continue
    for r in csv.DictReader(open(f"{folder}/{name}", encoding = "utf-8", errors = "replace")):
        try: day = datetime.datetime.strptime(r["PUBLISH_DATE"], "%d/%m/%Y").date(); price = float(r["PRODUCT_PRICE"])
        except (ValueError, KeyError, TypeError): continue
        if price <= 0: continue
        key = (r["TRADING_NAME"].strip(), r["ADDRESS"].strip(), r["LOCATION"].strip(), r["REGION_DESCRIPTION"].strip(), r["PRODUCT_DESCRIPTION"].strip())
        series.setdefault(key, {})[day] = price
end = max(max(s) for s in series.values())
span = [end - datetime.timedelta(days = k) for k in range(days - 1, -1, -1)]
kept = []
for key, s in sorted(series.items()):
    seen = [k for k, day in enumerate(span) if day in s]
    if not seen or seen[0] > 3 or seen[-1] < days - 4 or len(seen) < 0.9 * (days - seen[0]): continue
    x, now = [], None
    for day in span[seen[0]:]: now = s.get(day, now); x.append(now)
    kept.append((" | ".join(key).replace("\t", " "), x))
with open(out, "w") as g:
    for label, x in kept: g.write(label + "\t" + " ".join(f"{p:g}" for p in x) + "\n")
print(span[0], "to", end, days, "days |", len(series), "station fuels,", len(kept), "with full data")
