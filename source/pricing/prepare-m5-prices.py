# Weekly shelf prices of one Walmart store from the M5 file sell_prices.csv, as a third chain for
# the rival-price screen. Keeps items listed in every week of the file's last 270 weeks with at
# least CHANGES price changes, shuffles them with the seed and writes SAMPLE of them, one line
# per item: name <tab> comma-separated weekly prices.
# python3 -I prepare-m5-prices.py sell_prices.csv STORE CHANGES SAMPLE SEED out.txt
import csv, sys, random, collections
path, store, changes, sample, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
series = collections.defaultdict(dict); weeks = set()
with open(path) as f:
    for row in csv.DictReader(f):
        weeks.add(int(row["wm_yr_wk"]))
        if row["store_id"] == store: series[row["item_id"]][int(row["wm_yr_wk"])] = float(row["sell_price"])
order = sorted(weeks)[-270:]
kept = []
for item, s in sorted(series.items()):
    if all(w in s for w in order):
        p = [s[w] for w in order]
        n = sum(1 for a, b in zip(p, p[1:]) if a != b)
        if n >= changes: kept.append((item, p, n))
print(store, len(series), "items,", sum(1 for s in series.values() if all(w in s for w in order)), "listed in all 270 weeks,", len(kept), "with", changes, "or more price changes; median changes of kept", sorted(k[2] for k in kept)[len(kept) // 2] if kept else 0)
random.Random(seed).shuffle(kept)
with open(out, "w") as f:
    for item, p, n in kept[:sample]: f.write(f"{store} {item}\t" + ",".join(f"{x:.2f}" for x in p) + "\n")
