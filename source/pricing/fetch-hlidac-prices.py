# Downloads the price history of products of one Czech online shop from the public data files of
# Hlídač shopů (www.hlidacshopu.cz, code at github.com/topmonks/hlidac-shopu),
#       https://data.hlidacshopu.cz/items/SHOP/PRODUCT/price-history.json
# into FOLDER, one file PRODUCT.json per product that has one. IDS is a file with one product id per
# line, as the shop's addresses give it (lib/shops.mjs of the code): at tetadrogerie.cz the path after
# /eshop/katalog/, at alza.cz the digits after "-d", at datart.cz the last part of the path without
# .html, at okay.cz the last part of the path, at benu.cz, pilulka.cz and lekarna.cz the first part
# of the path, and at mountfield.cz the path with / replaced by - in lower case. The ids of a shop
# can be taken from the addresses the Internet Archive lists for it
# (web.archive.org/cdx/search/cdx?url=SHOP/...&matchType=prefix&fl=original&collapse=urlkey). Six
# downloads run at a time and products already in FOLDER are skipped.
# python3 -I fetch-hlidac-prices.py SHOP IDS FOLDER
import concurrent.futures, os, sys, urllib.error, urllib.parse, urllib.request
shop, ids, folder = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(folder, exist_ok = True)
products = [line.strip() for line in open(ids) if line.strip()]
products = [p for p in dict.fromkeys(products) if not os.path.exists(f"{folder}/{p.replace('/', '_')}.json")]

def fetch(product):
    url = f"https://data.hlidacshopu.cz/items/{shop}/{urllib.parse.quote(product, safe = '')}/price-history.json"
    for attempt in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers = {"User-Agent": "curl/8"}), timeout = 30) as reply: body = reply.read()
            open(f"{folder}/{product.replace('/', '_')}.json", "wb").write(body)
            return 200
        except urllib.error.HTTPError as error:
            return error.code
        except Exception:
            continue
    return -1

with concurrent.futures.ThreadPoolExecutor(6) as pool: codes = list(pool.map(fetch, products))
print(shop, len(products), "asked,", codes.count(200), "found,", sum(c in (403, 404) for c in codes), "without a file,", sum(c not in (200, 403, 404) for c in codes), "failed")
