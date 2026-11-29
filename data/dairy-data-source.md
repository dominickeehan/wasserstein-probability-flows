# Dairy prices

`dairy-prices-twice-monthly.csv` has the prices in US dollars per tonne of anhydrous milk fat (AMF),
butter (BUT), buttermilk powder (BMP), skim milk powder (SMP) and whole milk powder (WMP) at the two
Global Dairy Trade (GDT) events of every month from June 2010 to May 2026. `Auction` is 1 for the first
event of the month and 2 for the second.

## June 2010 to May 2024

The first 336 rows are the original `dairy-prices.csv` of commit `7b0d18d`. `dairy-prices.csv` is its
first event of each month.

Checked against the GDT events in `odow/dairy-analytics`:

- GDT held one event a month from June to August 2010. The second rows of those months
  (5000, 4450, 3250, 3250, 3600 and so on) are not GDT events.
- AMF, SMP and WMP match every other row exactly.
- BUT differs in 62 rows from June 2010 to February 2013 (median 2%, at most 9.7%). BMP differs in 18
  rows from 2010 to 2012 (at most 2%). Every product matches from March 2013 on.
- BMP is not sold at every event. Its price repeats the previous event's at 87 of the 332 events to
  May 2024, mostly at the second event of the month.

## June 2024 to May 2026

The last 48 rows are the events from 4 June 2024 to 19 May 2026 in
`data/processed/gdt_events.csv` of https://github.com/odow/dairy-analytics, downloaded on 23 November
2026. That file runs to 3 November 2026, but June to November 2026 is not a complete year from June.
