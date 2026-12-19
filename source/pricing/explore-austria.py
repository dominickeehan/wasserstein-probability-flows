# Weekday of price changes and length of low-price spells by year, Billa and Spar.
import json, sys, collections, datetime
items = json.load(open(sys.argv[1]))
D = lambda s: datetime.date.fromisoformat(s)
for store in ["billa", "spar"]:
    weekday = collections.defaultdict(lambda: [0]*7)
    spell = collections.defaultdict(list)
    gaps = collections.defaultdict(list)
    n = 0
    for it in items:
        if it["store"] != store or not it.get("priceHistory"): continue
        h = sorted(it["priceHistory"], key = lambda x: x["date"])
        if h[0]["date"] > "2018-01-01" or h[-1]["date"] < "2026-06-01" or len(h) < 40: continue
        n += 1
        for k, x in enumerate(h):
            d = D(x["date"]); weekday[d.year][d.weekday()] += 1
            if 0 < k < len(h) - 1 and x["price"] < h[k-1]["price"] and h[k+1]["price"] > x["price"]:
                spell[d.year].append((D(h[k+1]["date"]) - d).days)
    print(store, n, "products from before 2018 to mid 2026 with 40+ changes")
    for y in sorted(weekday):
        s = sorted(spell[y]); m = len(s)
        q = lambda p: s[int(p*(m-1))] if m else -1
        print(f"  {y}: changes by weekday Mon..Sun {weekday[y]}  low-price spells {m}, days 10% {q(.1)} 25% {q(.25)} median {q(.5)} 75% {q(.75)} 90% {q(.9)}")
