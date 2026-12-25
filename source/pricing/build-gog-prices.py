# Price change records of every product of the GOG store in US dollars, from an extracted GOG Database
# dump (www.gogdb.org/backups_v3/products, one folder per product with prices.json and
# product.json), as a file that prices-from-changes.py reads: the final price after each change, one
# record per day (the last of the day). Products that are free at any time or have no US price are
# left out.
# python3 -I build-gog-prices.py EXTRACTED-FOLDER out.json
import json, os, sys
folder, out = sys.argv[1], sys.argv[2]
items = []
for product in sorted(os.listdir(folder)):
    path = f"{folder}/{product}/prices.json"
    if not os.path.exists(path): continue
    records = (json.load(open(path)).get("US") or {}).get("USD") or []
    records = sorted((r for r in records if r.get("date")), key = lambda r: r["date"])
    if not records or any(r.get("price_final") is None or r["price_final"] <= 0 for r in records): continue
    by_day = {r["date"][:10]: r["price_final"] / 100 for r in records}
    try: title = json.load(open(f"{folder}/{product}/product.json")).get("title") or ""
    except (OSError, ValueError): title = ""
    items.append({"store": "gog", "id": product, "name": title, "priceHistory": [{"date": d, "price": p} for d, p in sorted(by_day.items())]})
json.dump(items, open(out, "w"))
print(len(items), "products with US prices,", sum(len(it["priceHistory"]) for it in items), "records,", min(it["priceHistory"][0]["date"] for it in items), "to", max(it["priceHistory"][-1]["date"] for it in items))
