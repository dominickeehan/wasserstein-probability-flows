# Weekly prices (last price seen in each week ending on a Saturday) of every product with full data at each
# Canadian chain. A chain starts in the first week with at least half of its usual number of products
# (a small basket was collected before that) and keeps its longest stretch of weeks with at most four weeks in a row
# with no record of the chain. Full data means seen by four weeks after the start of that stretch, in its last four
# weeks and in at least 90% of the weeks between with records of the chain (gaps filled with the last price). Prices over
# 30 times the product's median were recorded in cents and are converted to dollars.
# unzip -p ZIP hammer-4-raw.csv | python3 -I prices-canada.py PRODUCTS SAMPLE OUTPUT-PREFIX
import csv, sys, array, datetime as D, collections, random, statistics
vendor, name = {}, {}
for r in csv.DictReader(open(sys.argv[1], encoding = "utf-8", errors = "replace")):
    vendor[r["id"]] = r["vendor"]; name[r["id"]] = " ".join((r["product_name"] + " " + (r["units"] or "")).split())[:80]
start, W, week_of, prices = D.date(2024, 3, 2), 146, {}, {}
reader = csv.reader(sys.stdin); next(reader)
for r in reader:
    if len(r) != 6: continue
    stamp = r[0][:10].replace("-", "")[:8]; w = week_of.get(stamp)
    if w is None:
        try: w = max(0, (D.datetime.strptime(stamp, "%Y%m%d").date() - start).days + 6) // 7
        except ValueError: w = -1
        week_of[stamp] = w
    if not 0 <= w < W: continue
    try: p = float(r[1].replace("$", "").strip())
    except ValueError: continue
    if p <= 0: continue
    a = prices.get(r[5])
    if a is None: a = prices[r[5]] = array.array("d", bytes(8 * W))
    a[w] = p
# First and last week of the longest stretch between begin and end with at most four unobserved weeks in a row.
def stretch(weeks):
    runs, first = [], weeks[0]
    for a, b in zip(weeks, weeks[1:]):
        if b - a > 5: runs.append((first, a)); first = b
    runs.append((first, weeks[-1]))
    return max(runs, key = lambda r: r[1] - r[0])
by = collections.defaultdict(list)
for id, a in prices.items(): by[vendor.get(id, "?")].append((id, a))
for chain, v in sorted(by.items()):
    if chain == "?": continue
    number = [sum(a[w] > 0 for _, a in v) for w in range(W)]; usual = statistics.median(number); end = max(w for w in range(W) if number[w] > usual / 2); begin = min(w for w in range(W) if number[w] >= usual / 2)
    begin, end = stretch([w for w in range(begin, end + 1) if number[w] > 0]); early, broken, kept, cents = 0, 0, [], collections.Counter()
    for id, a in v:
        seen = [w for w in range(begin, end + 1) if a[w] > 0]
        if not seen or seen[0] > begin + 3: continue
        early += 1
        if seen[-1] < end - 3 or len(seen) < 0.9 * sum(1 for w in range(seen[0], end + 1) if number[w] > 0): continue
        middle = statistics.median(a[w] for w in seen)
        wrong = [w for w in seen if a[w] > 30 * middle]
        for w in wrong: a[w] = round(a[w] / 100, 2); cents[w] += 1
        broken += bool(wrong)
        x, now = [], None
        for w in range(seen[0], end + 1): now = a[w] if a[w] > 0 else now; x.append(now)
        kept.append((id + " " + name.get(id, ""), x))
    total = len(kept); kept.sort(); random.Random(1).shuffle(kept)
    with open(f"{sys.argv[3]}{chain.lower()}.tsv", "w") as g:
        for n, x in kept[:int(sys.argv[2])]: g.write(n + "\t" + " ".join(f"{p:g}" for p in x) + "\n")
    print(chain, start + D.timedelta(7 * begin), "to", start + D.timedelta(7 * end), end + 1 - begin, "weeks,", sum(1 for w in range(begin, end + 1) if number[w] == 0), "unobserved |", early, "products from the start,", total, "with full data,", broken, "with prices in cents converted (weeks", cents.most_common(4), "),", min(total, int(sys.argv[2])), "written")
