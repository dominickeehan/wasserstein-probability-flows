# Weekly price per product and grocer (the last price seen in each week ending on a Saturday) from
# the Canadian file. Keeps series that start by the end of September 2024, are seen in one of the last
# four weeks, are seen in 80% of their weeks and have at least 10 price changes. Gaps are filled with
# the last price. unzip -p ZIP hammer-4-raw.csv | python3 -I build.py PRODUCTS OUTPUT
import csv, sys, array, datetime as D, collections, re
vendor, name = {}, {}
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8", errors="replace")):
    vendor[r["id"]] = r["vendor"]; name[r["id"]] = (r["product_name"] + " " + (r["units"] or ""))[:80].replace("\t", " ").replace("\n", " ")
start, W = D.date(2024, 3, 2), 146
week_of, prices, rows, bad = {}, {}, 0, 0
reader = csv.reader(sys.stdin); next(reader)
number = re.compile(r"\d+(?:\.\d+)?")
for r in reader:
    rows += 1
    if len(r) != 6: bad += 1; continue
    stamp = r[0][:10].replace("-", "")[:8]
    w = week_of.get(stamp)
    if w is None:
        try: w = max(0, (D.datetime.strptime(stamp, "%Y%m%d").date() - start).days + 6) // 7
        except ValueError: w = -1
        week_of[stamp] = w
    if not 0 <= w < W: bad += 1; continue
    p = r[1].replace("$", "").strip()
    try: p = float(p)
    except ValueError: bad += 1; continue
    if p <= 0: bad += 1; continue
    a = prices.get(r[5])
    if a is None: a = prices[r[5]] = array.array("d", bytes(8 * W))
    a[w] = p
last_week = min(max(week_of.values()), W - 1); print(rows, "rows,", bad, "unused,", len(prices), "products, last week", last_week)
every, kept = collections.Counter(), collections.Counter()
limit = ((D.date(2024, 9, 30) - start).days + 6) // 7
cents, mended = 0, set()
with open(sys.argv[2], "w") as g:
    for id, a in prices.items():
        v = vendor.get(id, "?"); every[v] += 1
        seen = [w for w in range(last_week + 1) if a[w] > 0]
        # Some prices were read in cents. A price over 30 times the median of the series is divided by 100.
        middle = sorted(a[w] for w in seen)[len(seen) // 2]
        for w in seen:
            if a[w] > 30 * middle: a[w] = round(a[w] / 100, 2); cents += 1; mended.add(id)
        if seen[0] > limit or seen[-1] < last_week - 3: continue
        # Start at the first week from which 80% of the weeks are seen (the small basket came first).
        first = seen[0]
        if len(seen) < 0.8 * (last_week + 1 - first): continue
        x, now = [], None
        for w in range(first, last_week + 1):
            now = a[w] if a[w] > 0 else now; x.append(now)
        if sum(p != q for p, q in zip(x, x[1:])) < 10: continue
        kept[v] += 1; g.write("\t".join([v, id, name.get(id, ""), " ".join(f"{p:g}" for p in x)]) + "\n")
print("series", dict(every)); print("kept", dict(kept))
print(cents, "prices in cents mended in", collections.Counter(vendor.get(i, "?") for i in mended))
