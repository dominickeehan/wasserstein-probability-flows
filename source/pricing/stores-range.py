# Per store of the heisse-preise.io file: products with a price history, the dates between which
# the store has price records, and how many products have records at least 100 weeks apart
# with at least 10 and at least 20 price records.
# python3 -I stores-range.py latest-canonical.json
import json, sys, collections, datetime
items = json.load(open(sys.argv[1]))
by = collections.defaultdict(list)
for it in items:
    h = it.get("priceHistory") or []
    if h: by[it["store"]].append(sorted(x["date"] for x in h))
D = datetime.date.fromisoformat
for store, hs in sorted(by.items()):
    days = sorted(d for h in hs for d in h)
    first, last = days[len(days) // 100], days[-1 - len(days) // 100]
    long = [h for h in hs if (D(h[-1]) - D(h[0])).days >= 700]
    n10 = sum(1 for h in long if len(h) >= 10); n20 = sum(1 for h in long if len(h) >= 20)
    print(f"{store:12s} {len(hs):6d} products, records {first} to {last} (1% to 99% of records), {len(long):6d} span 100+ weeks, {n10:5d} with 10+ records, {n20:5d} with 20+")
