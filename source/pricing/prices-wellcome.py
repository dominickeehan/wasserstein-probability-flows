# Weekly prices of every Wellcome product with full data from 30 April 2022, after the gap in the Hong Kong files
# (July 2021 to April 2022). Same rule as prices-hong-kong.py: calendar weeks ending on a Saturday, the longest
# stretch with at most four unobserved weeks in a row, seen in the first and the last four weeks of it and in at
# least 90% of its observed weeks, gaps filled with the last price. All such products are written.
# python3 -I prices-wellcome.py FOLDER OUTPUT
import csv, os, sys, datetime
folder, out = sys.argv[1], sys.argv[2]
D = datetime.date.fromisoformat
files = sorted(f for f in os.listdir(folder) if f.endswith(".csv") and f >= "2022-04-30.csv"); week_of = {f: (D(f[:10]) - D(files[0][:10])).days // 7 for f in files}; W = week_of[files[-1]] + 1
series, names, observed = {}, {}, set()
for f in files:
    for r in csv.DictReader(open(os.path.join(folder, f), encoding = "utf-8-sig")):
        if r["Supermarket Code"] != "WELLCOME": continue
        try: p = float(r["Price"])
        except (ValueError, TypeError): continue
        if p > 0: series.setdefault(r["Product Code"], [None] * W)[week_of[f]] = p; names[r["Product Code"]] = f'{r["Brand"]} {r["Product Name"]}'.replace("\t", " "); observed.add(week_of[f])

# First and last week of the longest stretch with at most four unobserved weeks in a row.
weeks = sorted(observed); runs, start = [], weeks[0]
for a, b in zip(weeks, weeks[1:]):
    if b - a > 5: runs.append((start, a)); start = b
runs.append((start, weeks[-1])); begin, end = max(runs, key = lambda r: r[1] - r[0])

kept, early = [], 0
for code, s in sorted(series.items()):
    seen = [w for w in range(begin, end + 1) if s[w] is not None]
    if not seen or seen[0] > begin + 3: continue
    early += 1
    if seen[-1] < end - 3 or len(seen) < 0.9 * sum(1 for w in range(seen[0], end + 1) if w in observed): continue
    x, now = [], None
    for w in range(seen[0], end + 1): now = s[w] if s[w] is not None else now; x.append(now)
    kept.append((code + " " + names[code], x))
with open(out, "w") as g:
    for n, x in kept: g.write(n + "\t" + " ".join(f"{p:g}" for p in x) + "\n")
print("Wellcome", D(files[0][:10]) + datetime.timedelta(7 * begin), "to", D(files[0][:10]) + datetime.timedelta(7 * end), end + 1 - begin, "weeks,", sum(1 for w in range(begin, end + 1) if w not in observed), "unobserved |", early, "products from the start,", len(kept), "with full data and written")
