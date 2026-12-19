# Weekly prices of every product with full data at each Hong Kong chain. Weeks are calendar weeks ending
# on a Saturday, and a week with no file or no record of the chain is unobserved. Each chain keeps its
# longest stretch of weeks with at most four unobserved weeks in a row. Full data means seen in the first
# and the last four weeks of that stretch and in at least 90% of its observed weeks (gaps filled with
# the last price).
# python3 -I prices-hong-kong.py FOLDER SAMPLE OUTPUT-PREFIX
import csv, os, sys, collections, random, datetime
folder, sample, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
D = datetime.date.fromisoformat
files = sorted(f for f in os.listdir(folder) if f.endswith(".csv")); week_of = {f: (D(f[:10]) - D(files[0][:10])).days // 7 for f in files}; W = week_of[files[-1]] + 1
series, names, observed = collections.defaultdict(lambda: [None] * W), {}, collections.defaultdict(set)
for f in files:
    for r in csv.DictReader(open(os.path.join(folder, f), encoding = "utf-8-sig")):
        try: p = float(r["Price"])
        except (ValueError, TypeError): continue
        if p > 0: series[r["Supermarket Code"], r["Product Code"]][week_of[f]] = p; names[r["Product Code"]] = f'{r["Brand"]} {r["Product Name"]}'.replace("\t", " "); observed[r["Supermarket Code"]].add(week_of[f])

# First and last week of the longest stretch of each chain with at most four unobserved weeks in a row.
def stretch(weeks):
    weeks = sorted(weeks); runs, begin = [], weeks[0]
    for a, b in zip(weeks, weeks[1:]):
        if b - a > 5: runs.append((begin, a)); begin = b
    runs.append((begin, weeks[-1]))
    return max(runs, key = lambda r: r[1] - r[0])
span = {chain: stretch(weeks) for chain, weeks in observed.items()}

kept, early = collections.defaultdict(list), collections.Counter()
for (chain, code), s in sorted(series.items()):
    begin, end = span[chain]
    seen = [w for w in range(begin, end + 1) if s[w] is not None]
    if not seen or seen[0] > begin + 3: continue
    early[chain] += 1
    if seen[-1] < end - 3 or len(seen) < 0.9 * sum(1 for w in range(seen[0], end + 1) if w in observed[chain]): continue
    x, now = [], None
    for w in range(seen[0], end + 1): now = s[w] if s[w] is not None else now; x.append(now)
    kept[chain].append((code + " " + names[code], x))
for chain, v in kept.items():
    total = len(v); random.Random(1).shuffle(v); begin, end = span[chain]
    with open(f"{out}{chain.lower()}.tsv", "w") as g:
        for n, x in v[:sample]: g.write(n + "\t" + " ".join(f"{p:g}" for p in x) + "\n")
    print(chain, D(files[0][:10]) + datetime.timedelta(7 * begin), "to", D(files[0][:10]) + datetime.timedelta(7 * end), end + 1 - begin, "weeks,", sum(1 for w in range(begin, end + 1) if w not in observed[chain]), "unobserved |", early[chain], "products from the start,", total, "with full data,", min(total, sample), "written")
