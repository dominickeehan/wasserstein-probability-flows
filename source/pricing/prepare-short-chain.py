# Weekly prices (the price in force each Saturday) of one store of the heisse-preise.io file whose
# records cover only 2023 to 2025. Keeps the products first recorded before FIRST_BEFORE, with a
# record after LAST_AFTER and at least RECORDS price records, from the first record to the store's
# last record day. Saturdays with no record for any product of the store in the ten days before
# are left out. One line per product: store id name <tab> prices.
# With START and END in the environment, only the records of a long-lived store between those days
# are used (the price in force at START is the first record), and SAMPLE keeps a random sample.
# python3 -I prepare-short-chain.py latest-canonical.json STORE FIRST_BEFORE LAST_AFTER RECORDS out.txt
import json, sys, datetime, bisect, os, random
path, store, first_before, last_after, records, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
items = json.load(open(path))
D = datetime.date.fromisoformat
active = sorted({D(x["date"]) for it in items if it["store"] == store for x in (it.get("priceHistory") or [])})
gaps = sorted(((b - a).days, a.isoformat()) for a, b in zip(active, active[1:]))[-3:]
print(store, "records", active[0], "to", active[-1], "longest gaps in days", gaps)
kept = []
for it in items:
    if it["store"] != store or not it.get("priceHistory"): continue
    h = sorted(it["priceHistory"], key = lambda x: x["date"])
    if "START" in os.environ:
        before = [x for x in h if x["date"] <= os.environ["START"]]
        h = ([{"date": os.environ["START"], "price": before[-1]["price"]}] if before else []) + [x for x in h if os.environ["START"] < x["date"] <= os.environ["END"]]
        if not h: continue
    if h[0]["date"] > first_before or h[-1]["date"] < last_after or len(h) < records: continue
    if any(x["price"] is None or x["price"] <= 0 for x in h): continue
    kept.append((it["id"], " ".join(it["name"].split()), h))
kept.sort(key = lambda k: k[0])
if "SAMPLE" in os.environ:
    random.Random(1).shuffle(kept)
    kept = kept[:int(os.environ["SAMPLE"])]
last = min(active[-1], D(os.environ["END"])) if "END" in os.environ else active[-1]
weeks = []
with open(out, "w") as f:
    for id, name, h in kept:
        dates = [D(x["date"]) for x in h]
        day = dates[0] + datetime.timedelta(days = (5 - dates[0].weekday()) % 7)
        prices = []
        while day <= last:
            i = bisect.bisect_right(active, day)
            if i > 0 and (day - active[i - 1]).days < 10: prices.append(h[bisect.bisect_right(dates, day) - 1]["price"])
            day += datetime.timedelta(days = 7)
        weeks.append(len(prices))
        f.write(f"{store} {id} {name}\t" + ",".join(f"{p:.2f}" for p in prices) + "\n")
weeks.sort()
print(store, len(kept), "products kept, weeks", weeks[0] if weeks else 0, "to", weeks[-1] if weeks else 0, "median", weeks[len(weeks) // 2] if weeks else 0)
