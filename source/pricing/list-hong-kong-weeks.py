# One archive version per week, the last one up to each Saturday (from the last six days).
import json, sys, datetime as D
stamps = sorted({t for f in sys.argv[1:] for t in json.load(open(f))["timestamps"]})
days = {D.datetime.strptime(t[:8], "%Y%m%d").date(): t for t in stamps}
day = D.date(2020, 6, 6)
while day <= D.date(2026, 12, 12):
    for back in range(6):
        t = days.get(day - D.timedelta(back))
        if t: print(day.isoformat(), t); break
    else: print(day.isoformat(), "missing")
    day += D.timedelta(7)
