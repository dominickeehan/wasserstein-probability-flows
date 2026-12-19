# Per store: products, first history date (5% quantile), and how many products have a history
# from before September 2023 to after May 2026 with at least 15 and at least 30 price changes.
# python3 -I stores-austria.py latest-canonical.json
import json, sys, collections
items = json.load(open(sys.argv[1]))
by = collections.defaultdict(list)
for it in items:
    h = it.get("priceHistory") or []
    if h: by[it["store"]].append(h)
for store, hs in sorted(by.items()):
    firsts = sorted(min(x["date"] for x in h) for h in hs)
    long = [h for h in hs if min(x["date"] for x in h) < "2023-09-01" and max(x["date"] for x in h) > "2026-06-01"]
    n15 = sum(1 for h in long if len(h) > 15); n30 = sum(1 for h in long if len(h) > 30)
    changes = sorted(len(h) - 1 for h in long)
    print(f"{store:12s} {len(hs):6d} products, earliest histories from {firsts[len(firsts) // 20]}, {len(long):6d} span Sep 2023 to Jun 2026, {n15:5d} with 15+ changes, {n30:5d} with 30+, median changes {changes[len(changes) // 2] if changes else 0}")
