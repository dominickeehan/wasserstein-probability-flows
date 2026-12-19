# Products sold by both Billa and Spar with long price histories: same unit and quantity and the
# same set of name tokens after lowercasing and dropping punctuation, or, failing that, a token
# overlap (Jaccard) of at least 0.75 where each is the other's best match. Writes one line per
# pair: billa id | spar id | billa name | spar name <tab> weekly billa prices <tab> weekly spar
# prices, each the price in force on Saturdays from the later first date to 12 December 2026,
# leaving out Saturdays with no price record at one of the chains in the ten days before.
# python3 -I match-chains.py latest-canonical.json out.txt
import json, sys, re, datetime, bisect, collections
items = json.load(open(sys.argv[1]))
D = datetime.date.fromisoformat
def tokens(name):
    return frozenset(t for t in re.sub(r"[^a-z0-9äöüß ]", " ", name.lower()).split() if len(t) > 1)
pool = {"billa": [], "spar": []}
for it in items:
    if it["store"] not in pool or not it.get("priceHistory"): continue
    h = sorted(it["priceHistory"], key = lambda x: x["date"])
    if not (sys.argv[3] <= h[0]["date"] < sys.argv[4]) or h[-1]["date"] < "2026-03-01" or len(h) < 8: continue
    if any(x["price"] is None or x["price"] <= 0 for x in h): continue
    pool[it["store"]].append((it["id"], " ".join(it["name"].split()), tokens(it["name"]), (it.get("unit"), it.get("quantity")), h))
print({k: len(v) for k, v in pool.items()}, "long-history products")
by_size = collections.defaultdict(list)
for s in pool["spar"]: by_size[s[3]].append(s)
def jaccard(a, b): return len(a & b) / len(a | b) if a | b else 0.0
best_for_billa = {}
for b in pool["billa"]:
    cands = [(jaccard(b[2], s[2]), s) for s in by_size.get(b[3], [])]
    if cands:
        score, s = max(cands, key = lambda c: c[0])
        if score >= 0.75: best_for_billa[b[0]] = (score, s, b)
best_for_spar = {}
for bid, (score, s, b) in best_for_billa.items():
    if s[0] not in best_for_spar or score > best_for_spar[s[0]][0]: best_for_spar[s[0]] = (score, b)
pairs = [(score, b, s) for bid, (score, s, b) in best_for_billa.items() if best_for_spar[s[0]][1][0] == bid]
pairs.sort(key = lambda p: (p[1][0], p[2][0]))
print(len(pairs), "pairs,", sum(1 for p in pairs if p[0] == 1.0), "with identical tokens")
last = datetime.date(2026, 12, 12)
active = {st: sorted({D(x["date"]) for it in items if it["store"] == st for x in (it.get("priceHistory") or [])}) for st in ["billa", "spar"]}
def observed(day):
    return all((i := bisect.bisect_right(a, day)) > 0 and (day - a[i - 1]).days < 10 for a in active.values())
def weekly(h, first):
    dates = [D(x["date"]) for x in h]
    day = first + datetime.timedelta(days = (5 - first.weekday()) % 7)
    out = []
    while day <= last:
        if observed(day): out.append(h[bisect.bisect_right(dates, day) - 1]["price"])
        day += datetime.timedelta(days = 7)
    return out
with open(sys.argv[2], "w") as f:
    for score, b, s in pairs:
        first = max(D(b[4][0]["date"]), D(s[4][0]["date"]))
        pb, ps = weekly(b[4], first), weekly(s[4], first)
        f.write(f"{b[0]} | {s[0]} | {b[1]} | {s[1]}\t" + ",".join(f"{p:.2f}" for p in pb) + "\t" + ",".join(f"{p:.2f}" for p in ps) + "\n")
for score, b, s in pairs[:12]: print(f"  {score:.2f}  {b[1][:40]:40s} | {s[1][:40]:40s} | {b[3]} | now {b[4][-1]['price']} vs {s[4][-1]['price']}")
changes = [(len(b[4]), len(s[4])) for score, b, s in pairs]
print("pairs where both have 20+ price changes:", sum(1 for a, c in changes if a >= 20 and c >= 20), "; either 40+:", sum(1 for a, c in changes if a >= 40 or c >= 40))
