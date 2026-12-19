# Groups of comparable products at one store: same category code, unit and quantity, with price
# histories from before 2018 to after May 2026. Prints how many groups there are by size and a
# few examples.
import json, sys, collections
items = json.load(open(sys.argv[1])); store = sys.argv[2]
groups = collections.defaultdict(list)
for it in items:
    if it["store"] != store or not it.get("priceHistory"): continue
    d = [h["date"] for h in it["priceHistory"]]
    if min(d) > "2018-01-01" or max(d) < "2026-06-01": continue
    groups[(it.get("category"), it.get("unit"), it.get("quantity"))].append(it)
sizes = collections.Counter(min(len(g), 12) for g in groups.values())
print(store, "long-history products", sum(len(g) for g in groups.values()), "groups by size (12 = 12+):", sorted(sizes.items()))
shown = 0
for key, g in sorted(groups.items(), key = lambda kv: -len(kv[1])):
    if 5 <= len(g) <= 14 and shown < 14:
        shown += 1
        print(" ", key, len(g), "|", "; ".join(f'{it["name"][:26]} {it["price"]}' for it in g[:7]))
