# Products, first and last dates and price records per chain of the Austrian file, and products with
# at least 110 weeks of history and 5 or more price records.
import json, sys, collections, datetime, re
items = json.load(open(sys.argv[1])); D = datetime.date.fromisoformat
g = collections.defaultdict(list)
for it in items:
    h = it.get("priceHistory") or []
    if h: g[it["store"]].append((min(x["date"] for x in h), max(x["date"] for x in h), len(h)))
for s, v in sorted(g.items(), key = lambda x: -len(x[1])):
    last = max(b for a, b, n in v); good = sum(1 for a, b, n in v if a < "2023-09-01" and n >= 6)
    print(f"{s:10s} {len(v):7d} first {min(a for a, b, n in v)} last {last} early with 6+ records {good}")
