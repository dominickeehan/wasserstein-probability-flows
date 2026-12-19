# Groups of comparable products at one store, for pricing against the cheapest of them. Products
# need a price history from before 2018 to after May 2026 and at least 20 price changes. Within
# one category code, unit and quantity the products are sorted by median price and cut into
# groups of SIZE neighbours whose median prices are within 30% of each other. Writes one line
# per group: name <tab> weekly prices of product 1 <tab> ... (price in force on Saturdays from
# the latest first date to 12 December 2026, leaving out Saturdays with no price record at the
# store in the ten days before).
# python3 -I group-products.py latest-canonical.json STORE SIZE out.txt
import json, sys, datetime, bisect, collections, statistics
items = json.load(open(sys.argv[1])); store, size, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]
D = datetime.date.fromisoformat
keyed = collections.defaultdict(list)
for it in items:
    if it["store"] != store or not it.get("priceHistory"): continue
    h = sorted(it["priceHistory"], key = lambda x: x["date"])
    if h[0]["date"] > "2018-01-01" or h[-1]["date"] < "2026-06-01" or len(h) < 21: continue
    if any(x["price"] is None or x["price"] <= 0 for x in h): continue
    keyed[(it.get("category"), it.get("unit"), it.get("quantity"))].append((statistics.median(x["price"] for x in h), it["id"], " ".join(it["name"].split()), h))
last = datetime.date(2026, 12, 12)
active = {st: sorted({D(x["date"]) for it in items if it["store"] == st for x in (it.get("priceHistory") or [])}) for st in [store]}
def observed(day):
    return all((i := bisect.bisect_right(a, day)) > 0 and (day - a[i - 1]).days < 10 for a in active.values())
def weekly(h, first):
    dates = [D(x["date"]) for x in h]
    day = first + datetime.timedelta(days = (5 - first.weekday()) % 7)
    w = []
    while day <= last:
        if observed(day): w.append(h[bisect.bisect_right(dates, day) - 1]["price"])
        day += datetime.timedelta(days = 7)
    return w
groups = []
for key in sorted(keyed, key = str):
    g = sorted(keyed[key], key = lambda p: (p[0], p[1])); i = 0
    while i + size <= len(g):
        if g[i + size - 1][0] <= 1.3 * g[i][0]: groups.append((key, g[i:(i + size)])); i += size
        else: i += 1
print(store, len(groups), "groups of", size)
with open(out, "w") as f:
    for key, g in groups:
        first = max(D(p[3][0]["date"]) for p in g)
        f.write(f"{store} {key[0]} {key[2]}{key[1]}: " + " + ".join(p[2][:30] for p in g) + "\t" + "\t".join(",".join(f"{x:.2f}" for x in weekly(p[3], first)) for p in g) + "\n")
for key, g in groups[:6]: print("  ", key, "|", "; ".join(f"{p[2][:28]} {p[0]}" for p in g))
