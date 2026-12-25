# Price of every product at further Croatian chains in the cijene.dev archive, one day a week, as in
# croatia-week.py: the price charged by the most stores of the chain (ties go to the lower price), with the
# number of stores. A chain with no file on the Saturday takes the latest of the six days before it that has one.
# python3 -I croatia-more.py WEEKS OUTPUT-FOLDER CHAIN [CHAIN ...]
import collections, concurrent.futures, csv, datetime, io, os, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from remote_zip import Remote
weeks, out, chains = open(sys.argv[1]).read().split(), sys.argv[2], sys.argv[3:]

def week(date):
    left, last = [c for c in chains if not os.path.exists(f"{out}/{date}-{c}.tsv")], datetime.date.fromisoformat(date)
    for back in range(7):
        if not left: break
        day = (last - datetime.timedelta(days = back)).isoformat()
        try: z = zipfile.ZipFile(io.BufferedReader(Remote(f"https://api.cijene.dev/v0/archive/{day}.zip"), buffer_size = 1 << 20)); names = set(z.namelist())
        except Exception: continue
        for chain in list(left):
            if f"{chain}/prices.csv" not in names: continue
            seen, counts = set(), collections.defaultdict(collections.Counter)
            for r in csv.DictReader(io.TextIOWrapper(z.open(f"{chain}/prices.csv"), encoding = "utf-8", errors = "replace")):
                key = (r["store_id"], r["product_id"])
                if key in seen: continue
                try: p = round(float(r["price"]), 2)
                except (ValueError, TypeError): continue
                if p > 0: seen.add(key); counts[r["product_id"]][p] += 1
            if not counts: continue
            with open(f"{out}/{date}-{chain}.tsv", "w") as g:
                for product, c in counts.items(): p, n = min(c.items(), key = lambda q: (-q[1], q[0])); g.write(f"{product}\t{p:g}\t{n}\t{sum(c.values())}\n")
            if date == weeks[-1] and f"{chain}/products.csv" in names: open(f"{out}/{date}-{chain}-products.csv", "wb").write(z.read(f"{chain}/products.csv"))
            left.remove(chain)
    return f"{date} missing: {' '.join(left) or 'none'}"

with concurrent.futures.ThreadPoolExecutor(5) as pool:
    for line in pool.map(week, weeks): print(line, flush = True)
