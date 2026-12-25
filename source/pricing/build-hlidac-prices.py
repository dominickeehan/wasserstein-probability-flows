# Price records of one Czech online shop from Hlídač shopů (www.hlidacshopu.cz), as a file that
# prices-from-changes.py reads. FOLDER holds one file per product, as served at
#       https://data.hlidacshopu.cz/items/SHOP/PRODUCT/price-history.json
# with entries {"d": day, "c": price in koruna or null when the product was not on offer, "o": crossed-out
# price}. The entries are a record of changes, so a product whose last entry has a price is still on
# offer and gets one more record at that price on END (the last day any product of the folder has an
# entry), which prices-from-changes.py needs to see that it is still on sale. Entries without a price
# are left out, so those days keep the last price.
# python3 -I build-hlidac-prices.py FOLDER SHOP out.json
import json, os, sys
folder, shop, out = sys.argv[1], sys.argv[2], sys.argv[3]
histories = {}
for name in sorted(os.listdir(folder)):
    if not name.endswith(".json"): continue
    try: entries = json.load(open(f"{folder}/{name}")).get("entries") or []
    except (OSError, ValueError, AttributeError): continue
    entries = sorted((e for e in entries if e.get("d")), key = lambda e: e["d"])
    if entries: histories[name[:-5]] = entries
end = max(e[-1]["d"] for e in histories.values())[:10]
items = []
for product, entries in histories.items():
    by_day = {e["d"][:10]: float(e["c"]) for e in entries if e.get("c") is not None and float(e["c"]) > 0}
    if not by_day: continue
    if entries[-1].get("c") is not None: by_day[end] = float(entries[-1]["c"])
    items.append({"store": shop, "id": product, "name": product, "priceHistory": [{"date": d, "price": p} for d, p in sorted(by_day.items())]})
json.dump(items, open(out, "w"))
print(shop, len(items), "products,", sum(len(it["priceHistory"]) for it in items), "records,", min(it["priceHistory"][0]["date"] for it in items), "to", end)
