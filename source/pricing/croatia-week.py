# Price of every product at Konzum, Lidl and Kaufland on one day of the cijene.dev archive: the price charged by the
# most stores of the chain (ties go to the lower price), with the number of stores. Reads only those chains' files
# from the remote zip and writes one small file per chain.
# python3 -I croatia-week.py DATE OUTPUT-FOLDER [CHAIN NAME-DATE] (one chain, saved under another day of the same week)
import csv, io, sys, zipfile, collections, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from remote_zip import Remote
date, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(io.BufferedReader(Remote(f"https://api.cijene.dev/v0/archive/{date}.zip"), buffer_size=1 << 22)); names = set(z.namelist())
only = sys.argv[3:5]
for chain in (only[:1] or ("konzum", "lidl", "kaufland")):
    if f"{chain}/prices.csv" not in names: print(date, chain, "missing"); continue
    seen, counts = set(), collections.defaultdict(collections.Counter)
    for r in csv.DictReader(io.TextIOWrapper(z.open(f"{chain}/prices.csv"), encoding="utf-8", errors="replace")):
        key = (r["store_id"], r["product_id"])
        if key in seen: continue
        try: p = round(float(r["price"]), 2)
        except (ValueError, TypeError): continue
        if p > 0: seen.add(key); counts[r["product_id"]][p] += 1
    with open(f"{out}/{only[1] if only else date}-{chain}.tsv", "w") as g:
        for product, c in counts.items(): p, n = min(c.items(), key=lambda q: (-q[1], q[0])); g.write(f"{product}\t{p:g}\t{n}\t{sum(c.values())}\n")
    print(date, chain, len(counts), "products", flush=True)
if not only and "konzum/products.csv" in names and date >= "2026-12":
    for chain in ("konzum", "lidl", "kaufland"):
        with z.open(f"{chain}/products.csv") as src, open(f"{out}/{date}-{chain}-products.csv", "wb") as dst: dst.write(src.read())
