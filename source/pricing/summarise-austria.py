# Summary of the Austrian supermarket price histories (heisse-preise.io, latest-canonical.json):
# per store the number of products, the span of their price histories and how many have long
# histories with many price changes.
import json, sys, collections, datetime
items = json.load(open(sys.argv[1]))
print(len(items), "products")
by = collections.defaultdict(list)
for it in items:
    by[it["store"]].append(it)
def span(it):
    d = [h["date"] for h in it["priceHistory"]]
    return min(d), max(d), len(d)
for store, its in sorted(by.items(), key = lambda kv: -len(kv[1])):
    spans = [span(it) for it in its if it.get("priceHistory")]
    first = min(s[0] for s in spans); last = max(s[1] for s in spans)
    long = [s for s in spans if s[0] <= "2021-01-01" and s[1] >= "2025-01-01"]
    busy = [s for s in long if s[2] >= 30]
    very = [s for s in long if s[2] >= 60]
    print(f"{store:12s} products {len(its):6d}  first {first}  last {last}  history from before 2021 to 2025+: {len(long):6d}, with 30+ price changes {len(busy):5d}, 60+ {len(very):5d}")
# A few long busy examples.
shown = 0
for it in items:
    if not it.get("priceHistory"): continue
    a, b, n = span(it)
    if a <= "2018-01-01" and b >= "2026-06-01" and n >= 80 and shown < 6:
        shown += 1
        hist = sorted(it["priceHistory"], key = lambda h: h["date"])
        print(it["store"], it["id"], it["name"][:50], n, "changes;", " ".join(f'{h["date"][2:]}:{h["price"]}' for h in hist[:14]), "...", " ".join(f'{h["date"][2:]}:{h["price"]}' for h in hist[-8:]))
