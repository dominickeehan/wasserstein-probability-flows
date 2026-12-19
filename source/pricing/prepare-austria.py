# Weekly prices of Austrian supermarket products from heisse-preise.io (latest-canonical.json):
# the price in force each Saturday, from the product's first recorded price to 12 December 2026.
# With OBSERVED=1 in the environment, Saturdays with no price record for any product of the store
# in the ten days before are left out (the store's records have holes of up to four months).
# Keeps the products of one store first recorded before 2018, with a price change after May 2026
# and at least 40 price changes, and writes a random sample of them (seed in the arguments), one
# line per product: store id name <tab> prices.
# python3 -I prepare-austria.py latest-canonical.json STORE SAMPLE SEED out.txt [SKIP]
# SKIP leaves out the first SKIP products of the shuffled list, for a second sample with no overlap.
# FIRST_BEFORE and EARLY_BEFORE replace the dates 2018-01-01 and 2019-06-01 of these rules. START
# starts every series no earlier than that day and counts the EARLY records from it.
# EARLY=k in the environment replaces the 40 price changes over the whole history by at least k
# price records before June 2019, so that products are chosen on what was known before the first decision.
import json, sys, random, datetime, bisect
path, store, sample, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
skip = int(sys.argv[6]) if len(sys.argv) > 6 else 0
import os
items = json.load(open(path))
active = sorted({datetime.date.fromisoformat(x["date"]) for it in items if it["store"] == store for x in (it.get("priceHistory") or [])})
def observed(day):
    i = bisect.bisect_right(active, day)
    return not os.environ.get("OBSERVED") or (i > 0 and (day - active[i - 1]).days < 10)
D = datetime.date.fromisoformat
first_before = os.environ.get("FIRST_BEFORE", "2018-01-01")
early_before = os.environ.get("EARLY_BEFORE", "2019-06-01")
start = os.environ.get("START", "0000-00-00")
kept = []
for it in items:
    if it["store"] != store or not it.get("priceHistory"): continue
    h = sorted(it["priceHistory"], key = lambda x: x["date"])
    if h[0]["date"] > first_before or h[-1]["date"] < "2026-06-01": continue
    if os.environ.get("EARLY"):
        if sum(1 for x in h if start <= x["date"] < early_before) < int(os.environ["EARLY"]): continue
    elif len(h) < 40: continue
    if any(x["price"] is None or x["price"] <= 0 for x in h): continue
    kept.append((it["id"], " ".join(it["name"].split()), h))
kept.sort(key = lambda k: k[0])
random.Random(seed).shuffle(kept)
chosen = kept[skip:(skip + sample)]
last = datetime.date(2026, 12, 12)
with open(out, "w") as f:
    for id, name, h in chosen:
        dates = [D(x["date"]) for x in h]
        begin = max(dates[0], D(start)) if "START" in os.environ else dates[0]
        day = begin + datetime.timedelta(days = (5 - begin.weekday()) % 7)
        prices = []
        while day <= last:
            if observed(day): prices.append(h[bisect.bisect_right(dates, day) - 1]["price"])
            day += datetime.timedelta(days = 7)
        f.write(f"{store} {id} {name}\t" + ",".join(f"{p:.2f}" for p in prices) + "\n")
print(store, len(kept), "products kept,", len(chosen), "written")
