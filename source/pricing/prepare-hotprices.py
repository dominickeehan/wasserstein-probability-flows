# Weekly prices (the price in force each Saturday) of one chain of hotprices.org (Woolworths or
# Coles, Australia), from the product's first record to the chain's last record day. Keeps the
# products first recorded before FIRST_BEFORE, with a record after LAST_AFTER and at least RECORDS
# price records. Saturdays with no record for any product in the ten days before are left out.
# SAMPLE in the environment keeps a random sample (seed 1). One line per product: chain id name <tab> prices.
# python3 -I prepare-hotprices.py FILE.json.gz CHAIN FIRST_BEFORE LAST_AFTER RECORDS out.txt
import gzip, json, sys, datetime, bisect, os, random
path, store, first_before, last_after, records, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
items = json.loads(gzip.open(path).read())
D = datetime.date.fromisoformat
active = sorted({D(x["date"]) for it in items for x in (it.get("priceHistory") or [])})
kept = []
for it in items:
    h = sorted(it.get("priceHistory") or [], key = lambda x: x["date"])
    if not h or h[0]["date"] > first_before or h[-1]["date"] < last_after or len(h) < records: continue
    if any(x["price"] is None or x["price"] <= 0 for x in h): continue
    kept.append((str(it["id"]), " ".join(str(it["name"]).split()), h))
kept.sort(key = lambda k: k[0])
total = len(kept)
if "SAMPLE" in os.environ:
    random.Random(1).shuffle(kept)
    kept = kept[:int(os.environ["SAMPLE"])]
last = active[-1]
weeks = []
with open(out, "w") as f:
    for id, name, h in kept:
        dates = [D(x["date"]) for x in h]
        day = dates[0] + datetime.timedelta(days = (5 - dates[0].weekday()) % 7)
        prices = []
        while day <= last:
            i = bisect.bisect_right(active, day)
            if i > 0 and (day - active[i - 1]).days < 10: prices.append(h[bisect.bisect_right(dates, day) - 1]["price"])
            day += datetime.timedelta(days = 7)
        weeks.append(len(prices))
        f.write(f"{store} {id} {name}\t" + ",".join(f"{p:.2f}" for p in prices) + "\n")
weeks.sort()
print(store, total, "products eligible,", len(kept), "written, weeks", weeks[0], "to", weeks[-1], "median", weeks[len(weeks) // 2])
