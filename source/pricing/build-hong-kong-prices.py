# Weekly price per product and chain from the weekly files. Writes one line per series that
# starts by the end of 2020, is still listed in the last month, is seen in 90% of the weeks and
# has at least 20 price changes: chain, product, name, prices (gaps filled with the last price).
import csv, os, sys, collections
folder, out = sys.argv[1], sys.argv[2]
files = sorted(f for f in os.listdir(folder) if f.endswith(".csv")); W = len(files)
series = collections.defaultdict(lambda: [None] * W); names = {}
for w, f in enumerate(files):
    for r in csv.DictReader(open(os.path.join(folder, f), encoding="utf-8-sig")):
        try: p = float(r["Price"])
        except (ValueError, TypeError): continue
        if p > 0: series[r["Supermarket Code"], r["Product Code"]][w] = p; names[r["Product Code"]] = f'{r["Brand"]} {r["Product Name"]}'
counts, kept = collections.Counter(), collections.Counter()
with open(out, "w") as g:
    for (chain, code), s in sorted(series.items()):
        seen = [w for w in range(W) if s[w] is not None]; first, last = seen[0], seen[-1]; counts[chain] += 1
        if files[first] > "2020-12-31.csv" or last < W - 5 or len(seen) < 0.9 * (W - first): continue
        x, now = [], None
        for w in range(first, W):
            now = s[w] if s[w] is not None else now; x.append(now)
        if sum(a != b for a, b in zip(x, x[1:])) < 20: continue
        kept[chain] += 1; g.write("\t".join([chain, code, names[code].replace("\t", " "), " ".join(f"{p:g}" for p in x)]) + "\n")
print(W, "weeks;", dict(counts), "series; kept", dict(kept))
