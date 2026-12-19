# Weekly prices (in force each Saturday) of every product with full data in a file that records
# price changes. Full data means a first price in the first four weeks of the chain's records and
# still on sale at the end (not flagged as gone at Billa, a price record in the last 26 weeks of the
# chain's records elsewhere, as those files have no such flag). Nothing is asked of how often the price
# changes. A Saturday with no record for any product in the ten days before is unobserved and keeps the
# last price. As at the other chains, the chain keeps its longest stretch of Saturdays with at most four
# unobserved in a row, and the start and end above are those of that stretch.
# START (optional, a day such as 2023-05-15) moves the start of the chain's records to that day. Full
# data then means a first price no later than four weeks after START, and every series starts on the
# first Saturday from START with the price in force that day.
# python3 -I prices-from-changes.py FILE CHAIN SAMPLE out.tsv [START]
import gzip, json, sys, datetime, bisect, random
path, chain, sample, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
start = sys.argv[5] if len(sys.argv) > 5 else None
items = json.loads(gzip.open(path).read()) if path.endswith(".gz") else json.load(open(path))
D, week = datetime.date.fromisoformat, datetime.timedelta(days = 7)
items = [it for it in items if (path.endswith(".gz") or it["store"] == chain) and it.get("priceHistory")]
active = sorted({D(x["date"]) for it in items for x in it["priceHistory"]}); begin, end = active[0], active[-1]
if start: begin = max(begin, D(start))
days, day = [], begin + datetime.timedelta(days = (5 - begin.weekday()) % 7)
while day <= end: days.append(day); day += week
observed = [bisect.bisect_right(active, day) > 0 and (day - active[bisect.bisect_right(active, day) - 1]).days < 10 for day in days]

# Longest stretch of Saturdays with at most four unobserved in a row.
seen = [k for k in range(len(days)) if observed[k]]; runs, first = [], seen[0]
for a, b in zip(seen, seen[1:]):
    if b - a > 5: runs.append((first, a)); first = b
runs.append((first, seen[-1])); a, b = max(runs, key = lambda r: r[1] - r[0])
if a > 0: begin = days[a]
if b < len(days) - 1: end = days[b]
days, observed = days[a:(b + 1)], observed[a:(b + 1)]
flagged = any(not it.get("unavailable") for it in items) and any(it.get("unavailable") for it in items)
early = kept = None; early, kept = 0, []
for it in items:
    h = sorted(it["priceHistory"], key = lambda x: x["date"])
    if D(h[0]["date"]) > begin + 4 * week: continue
    early += 1
    if (it.get("unavailable") if flagged else D(h[-1]["date"]) < end - 26 * week): continue
    if any(x["price"] is None or x["price"] <= 0 for x in h): continue
    kept.append((str(it["id"]), " ".join(str(it["name"]).split()), h))
kept.sort(key = lambda k: k[0]); total = len(kept); random.Random(1).shuffle(kept); kept = kept[:sample]
with open(out, "w") as f:
    for id, name, h in kept:
        dates = [D(x["date"]) for x in h]
        f.write(f"{id} {name}\t" + " ".join(f"{h[bisect.bisect_right(dates, day) - 1]['price']:g}" for day in days if day >= dates[0]) + "\n")
print(chain, begin, "to", end, len(days), "weeks,", len(days) - sum(observed), "unobserved |", early, "products from the start,", total, "with full data,", len(kept), "written")
