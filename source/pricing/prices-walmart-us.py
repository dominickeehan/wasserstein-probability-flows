# Weekly prices of every product at Walmart store CA_1 from the M5 competition data (the price is the average over
# the Walmart week), for the weeks starting in 2014 or later. Same full-data rule as the other chains: seen in the
# first and the last four weeks and in at least 90% of the weeks, gaps filled with the last price.
# python3 -I prices-walmart-us.py CALENDAR SELL-PRICES OUTPUT
import csv, sys
first = {}
for r in csv.DictReader(open(sys.argv[1])): first.setdefault(r["wm_yr_wk"], r["date"])
weeks = sorted(k for k, d in first.items() if d >= "2014-01-01"); index = {k: i for i, k in enumerate(weeks)}; W = len(weeks); series = {}
for r in csv.DictReader(open(sys.argv[2])):
    if r["store_id"] != "CA_1" or r["wm_yr_wk"] not in index: continue
    series.setdefault(r["item_id"], [None] * W)[index[r["wm_yr_wk"]]] = float(r["sell_price"])
kept, early = [], 0
for item, s in sorted(series.items()):
    seen = [w for w in range(W) if s[w] is not None]
    if seen[0] > 3: continue
    early += 1
    if seen[-1] < W - 4 or len(seen) < 0.9 * (W - seen[0]): continue
    x, now = [], None
    for w in range(seen[0], W): now = s[w] if s[w] is not None else now; x.append(now)
    kept.append((item, x))
with open(sys.argv[3], "w") as g:
    for n, x in kept: g.write(n + "\t" + " ".join(f"{p:g}" for p in x) + "\n")
print("Walmart US CA_1", first[weeks[0]], "to", first[weeks[-1]], W, "weeks |", early, "products from the start,", len(kept), "with full data and written")
