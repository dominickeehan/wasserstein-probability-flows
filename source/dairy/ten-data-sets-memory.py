# Memory of each data set and the look-ahead periods it gives. The memory is the number of periods after
# which the correlation between a value and a later value first falls to one half. It is measured on the
# first half of the history, which ends where the test starts, with each series standardised and the
# correlations averaged over the series. A memory under one year gives look-aheads of 1, 1.5 and 2 years,
# a memory of one to two years gives 2, 3 and 4 years and a longer memory gives 4, 6 and 8 years.
# python3 -I source/dairy/ten-data-sets-memory.py NAME...
import csv, sys, math

per_year = {"weekly": 52, "fortnightly": 24, "monthly": 12, "quarterly": 4, "half-yearly": 2, "yearly": 1}
table = {row["name"]: row for row in csv.DictReader(open("data/forecasting/ten-data-sets/data-sets.tsv"), delimiter = "\t")}

def memory(name):
        rows = list(csv.reader(open(f"data/forecasting/ten-data-sets/{name}.csv")))
        x = [[float(v) for v in row[1:]] for row in rows[1:]]
        T, J = len(x), len(x[0])
        x = x[:T//2]; n = len(x)
        mean = [sum(x[t][j] for t in range(n))/n for j in range(J)]
        variance = [sum((x[t][j] - mean[j])**2 for t in range(n))/n for j in range(J)]
        for L in range(1, n//3 + 1):
                correlation = sum(sum((x[t][j] - mean[j])*(x[t+L][j] - mean[j]) for t in range(n - L))/((n - L)*variance[j]) for j in range(J))/J
                if correlation <= 0.5: return T, L
        return T, None

def look_aheads(periods, frequency):
        p = per_year[frequency]
        years = (4, 6, 8) if periods is None or periods >= 2*p else ((2, 3, 4) if periods >= p else (1, 1.5, 2))
        return years, [round(y*p) for y in years]

if __name__ == "__main__":
        print("| %-28s | %-7s | %-16s | %-14s | %-16s | %-18s |" % ("data set", "periods", "memory", "memory", "look-ahead", "look-ahead"))
        print("|%s|%s|%s|%s|%s|%s|" % ("-"*30, "-"*9, "-"*18, "-"*16, "-"*18, "-"*20))
        for name in sys.argv[1:]:
                frequency = table[name]["frequency"]; T, periods = memory(name)
                years, lengths = look_aheads(periods, frequency)
                print("| %-28s | %-7d | %-16s | %-14s | %-16s | %-18s |" % (table[name]["label"], T, "none" if periods is None else "%d periods" % periods, "" if periods is None else "%.1f years" % (periods/per_year[frequency]),
                                                                         ", ".join("%g" % y for y in years) + " years", ", ".join(map(str, lengths)) + " periods"))
