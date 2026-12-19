# Products sold by both Coles and Woolworths (hotprices.org files): same size and the same name tokens
# after dropping the chain names, or a token overlap of at least 0.75 where each is the other's best
# match (or the overlap given as a seventh argument). Own brands are left out. Output as match-chains.py. Weekly prices on Saturdays.
# python3 -I match-australia.py COLES.gz WOOLIES.gz FIRST_BEFORE LAST_AFTER RECORDS out.txt
import gzip, json, sys, re, datetime, bisect, collections
D = datetime.date.fromisoformat
first_before, last_after, records = sys.argv[3], sys.argv[4], int(sys.argv[5])
items = {"coles": json.loads(gzip.open(sys.argv[1]).read()), "woolworths": json.loads(gzip.open(sys.argv[2]).read())}
active = {c: sorted({D(x["date"]) for it in v for x in (it.get("priceHistory") or [])}) for c, v in items.items()}
def tokens(n): return frozenset(t for t in re.sub(r"[^a-z0-9 ]", " ", n.lower().replace("'", "")).split() if len(t) > 1)
pool = {}
for c, v in items.items():
    pool[c] = []
    for it in v:
        h = sorted(it.get("priceHistory") or [], key = lambda x: x["date"])
        if not h or h[0]["date"] > first_before or h[-1]["date"] < last_after or len(h) < records or any(not x["price"] or x["price"] <= 0 for x in h): continue
        t = tokens(it["name"])
        if t & {"coles", "woolworths", "macro", "essentials"}: continue
        pool[c].append((str(it["id"]), " ".join(it["name"].split()), t, (it.get("unit"), it.get("quantity")), h))
print({c: len(v) for c, v in pool.items()}, "products", {c: (str(a[0]), str(a[-1])) for c, a in active.items()})
size = collections.defaultdict(list)
for s in pool["woolworths"]: size[s[3]].append(s)
j = lambda a, b: len(a & b) / len(a | b)
left, right = {}, {}
for b in pool["coles"]:
    c = [(j(b[2], s[2]), s) for s in size.get(b[3], [])]
    if c:
        score, s = max(c, key = lambda x: x[0])
        if score >= float(sys.argv[7]): left[b[0]] = (score, b, s)
for score, b, s in left.values():
    if s[0] not in right or score > right[s[0]][0]: right[s[0]] = (score, b, s)
last = min(a[-1] for a in active.values())
def observed(day): return all((i := bisect.bisect_right(a, day)) > 0 and (day - a[i - 1]).days < 10 for a in active.values())
n = []
with open(sys.argv[6], "w") as f:
    for score, b, s in sorted(right.values(), key = lambda p: p[1][0]):
        first = max(D(b[4][0]["date"]), D(s[4][0]["date"])); day = first + datetime.timedelta(days = (5 - first.weekday()) % 7); rows = [[], []]
        ds = [[D(x["date"]) for x in h[4]] for h in (b, s)]
        while day <= last:
            if observed(day):
                for r, h, d in zip(rows, (b, s), ds): r.append(h[4][bisect.bisect_right(d, day) - 1]["price"])
            day += datetime.timedelta(days = 7)
        n.append(len(rows[0])); f.write(f"{b[0]} | {s[0]} | {b[1]} | {s[1]}\t" + "\t".join(",".join(f"{p:.2f}" for p in r) for r in rows) + "\n")
print(len(n), "pairs,", sum(1 for v in right.values() if v[0] == 1), "identical tokens, weeks", min(n), max(n))
