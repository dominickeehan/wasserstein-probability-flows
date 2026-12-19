# Reads the monthly lists (download/YYYY-MM.xlsx) and writes prices.tsv with one row per package
# and month: month, group (substance | strength | form | package-size group), status, company,
# origin, purchase price per unit. python3 -I build.py READER DOWNLOAD_FOLDER OUTPUT
import sys, os, importlib.util
spec = importlib.util.spec_from_file_location("xlsxread", sys.argv[1]); reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
from concurrent.futures import ProcessPoolExecutor
def month(path):
    rows = list(reader.sheets(path).values())[0]; keys = sorted(rows); head = rows[keys[0]]
    at = {}
    for c, name in head.items():
        for key, start in [("status", "Status"), ("strength", "Styrka"), ("pack", "Förpackningsstorleksgr"), ("substance", "Substans"), ("form", "Beredningsform"), ("size", "Storlek"), ("price", "Apotekens inköpspris"), ("origin", "Ursprung"), ("company", "Företag")]:
            if name.strip().startswith(start) and key not in at: at[key] = c
    out, bad = [], 0
    for k in keys[1:]:
        r = rows[k]
        try: unit = float(r[at["price"]].replace(",", ".")) / float(r[at["size"]].replace(",", "."))
        except Exception: bad += 1; continue
        clean = lambda key: r.get(at[key], "").replace("\t", " ").strip()
        out.append((os.path.basename(path)[:7], " | ".join(clean(k) for k in ["substance", "strength", "form", "pack"]), clean("status"), clean("company"), clean("origin"), f"{unit:.6g}"))
    return out, bad, len(at)
if __name__ == "__main__":
    files = sorted(os.path.join(sys.argv[2], f) for f in os.listdir(sys.argv[2]) if f.endswith(".xlsx"))
    with ProcessPoolExecutor(4) as pool, open(sys.argv[3], "w") as f:
        for path, (out, bad, columns) in zip(files, pool.map(month, files)):
            for row in out: f.write("\t".join(row) + "\n")
            if bad > 5 or columns != 9: print(os.path.basename(path), len(out), "rows,", bad, "skipped,", columns, "columns")
    print(len(files), "months")
