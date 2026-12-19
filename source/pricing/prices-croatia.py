# Weekly prices at Konzum, Lidl and Kaufland from the files of croatia-week.py (one archive day per week ending on a
# Saturday, the price charged by the most stores). A chain starts in the first week with at least half of its usual
# number of products and keeps its longest stretch of weeks with at most four missing weeks in a row. Same full-data
# rule as the other chains: seen in the first and the last four weeks of that stretch and in at least 90% of its weeks
# that are not missing, gaps filled with the last price.
# python3 -I prices-croatia.py FOLDER WEEKS OUTPUT-PREFIX
import csv, sys, os, statistics
folder, days, out = sys.argv[1], open(sys.argv[2]).read().split(), sys.argv[3]
for chain in ("konzum", "lidl", "kaufland"):
    names = {}
    for r in csv.DictReader(open(f"{folder}/{days[-1]}-{chain}-products.csv", encoding="utf-8", errors="replace")): names[r["product_id"]] = " ".join(f'{r["brand"]} {r["name"]}'.split())[:80]
    weeks = [d for d in days if os.path.exists(f"{folder}/{d}-{chain}.tsv")]; count = {d: sum(1 for _ in open(f"{folder}/{d}-{chain}.tsv")) for d in weeks}
    usual = statistics.median(count.values()); start = days.index(next(d for d in weeks if count[d] >= usual / 2)); W = len(days) - start; series = {}
    for w, d in enumerate(days[start:]):
        if d not in count: continue
        for line in open(f"{folder}/{d}-{chain}.tsv"): p, x = line.split("\t")[:2]; series.setdefault(p, [None] * W)[w] = float(x)
    # First and last week of the longest stretch with at most four missing weeks in a row.
    observed = [w for w, d in enumerate(days[start:]) if d in count]; runs, first = [], observed[0]
    for a, b in zip(observed, observed[1:]):
        if b - a > 5: runs.append((first, a)); first = b
    runs.append((first, observed[-1])); begin, end = max(runs, key = lambda r: r[1] - r[0])
    kept, early = [], 0
    for code, s in sorted(series.items()):
        seen = [w for w in range(begin, end + 1) if s[w] is not None]
        if not seen or seen[0] > begin + 3: continue
        early += 1
        if seen[-1] < end - 3 or len(seen) < 0.9 * sum(1 for w in observed if seen[0] <= w <= end): continue
        x, now = [], None
        for w in range(seen[0], end + 1): now = s[w] if s[w] is not None else now; x.append(now)
        kept.append((code + " " + names.get(code, ""), x))
    with open(f"{out}{chain}.tsv", "w") as g:
        for n, x in kept: g.write(n.replace("\t", " ") + "\t" + " ".join(f"{p:g}" for p in x) + "\n")
    print(chain, days[start + begin], "to", days[start + end], end + 1 - begin, "weeks,", sum(1 for w in range(begin, end + 1) if w not in observed), "weeks missing |", early, "products from the start,", len(kept), "with full data and written")
