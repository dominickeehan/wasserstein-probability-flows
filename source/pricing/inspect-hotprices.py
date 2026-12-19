# Summarises a hotprices.org price file: its structure, the dates its price records cover and
# how many products have long histories.
# python3 -I inspect-hotprices.py FILE.json.gz
import gzip, json, sys, collections
raw = gzip.open(sys.argv[1]).read()
data = json.loads(raw)
print(type(data).__name__, len(data), "top-level entries,", len(raw) // 1000, "kB unpacked")
if isinstance(data, dict):
    print("keys", list(data.keys())[:12])
    for k, v in data.items():
        print(" ", k, type(v).__name__, len(v) if hasattr(v, "__len__") else v)
        if isinstance(v, list) and v: print("   first", json.dumps(v[0])[:400])
else:
    print("first", json.dumps(data[0])[:600])
import datetime
D = datetime.date.fromisoformat
hs = [sorted(x["date"] for x in it.get("priceHistory") or []) for it in data]
hs = [h for h in hs if h]
days = sorted(d for h in hs for d in h)
print("records", days[len(days) // 100], "to", days[-1 - len(days) // 100], "(1% to 99%), first day", days[0], "last day", days[-1])
firsts = sorted(h[0] for h in hs)
print("first record of a product: 5%", firsts[len(firsts) // 20], "median", firsts[len(firsts) // 2])
for weeks in (100, 130):
    long = [h for h in hs if (D(h[-1]) - D(h[0])).days >= 7 * weeks]
    print(weeks, "weeks or more:", len(long), "products,", sum(1 for h in long if len(h) >= 10), "with 10+ records,", sum(1 for h in long if len(h) >= 20), "with 20+,", sum(1 for h in long if len(h) >= 40), "with 40+")
active = sorted(set(days))
gaps = sorted(((D(b) - D(a)).days, a) for a, b in zip(active, active[1:]))[-4:]
print("days with records", len(active), "longest gaps", gaps)
