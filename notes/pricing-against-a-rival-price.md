# Pricing against a rival's shelf price

Written 15 December 2026 from the search of 14 to 15 December. Scores are profit lost against a
clairvoyant with SAA on all history set to 100, so lower is better. Nothing here is committed.

**Current best setup and results (17 December 2026).** See "Current best, 30 products of every supermarket" below. Everything needed to reproduce it is in
temp/pricing-current-best-2026-12-17, starting with its README.md.

## One problem per product in plain dollars (17 December 2026)

Each product has its own WPF11 problem on its own weekly prices in dollars and tunes its own λ, from 0.1 to 100 with 31 values
plus last week's price and equal weights. Windowing (up to 27 windows) and smoothing (24 shares) are also tuned for each product. The split
is 25% collecting, 25% tuning and 50% testing (80 weeks), one week at a time. All 18 supermarkets have been run in this way.

One problem for all 887 products does not suit WPF. The L1 distance between two weeks is then 970 to 1,354 dollars whether they are
1 or 104 weeks apart, so no past week looks more similar than another. Profit separates over products. If product prices are
independent then the likelihood and the L1 Wasserstein distance both separate as well, which gives one problem per product.

This table uses the old rule for ties (see "Current best" below for the current results). Scores are the profit lost summed over the 100 products, with equal weights at 100. Lower is better. The t statistics are over
weeks / over products and are negative when WPF11 is better. The two halves are the first and last 40 test weeks.

| Supermarket | Cost | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing | First half, windowing / smoothing / WPF11 | Second half |
|---|---|---|---|---|---|---|---|---|---|
| Woolworths | 0.3 | 108.6 | 76.8 | 77.9 | 76.2 | -2.0 / -2.0 | -0.7 / -0.6 | 74.7 / 75.1 / 75.0 | 78.7 / 80.4 / 77.3 |
| Woolworths | 0.5 | 111.2 | 66.3 | 68.8 | 64.0 | -4.4 / -3.7 | -2.4 / -2.4 | 67.2 / 67.3 / 64.6 | 65.5 / 70.0 / 63.5 |
| Woolworths | 0.7 | 115.5 | 48.4 | 49.2 | 45.9 | -3.5 / -3.4 | -3.9 / -3.6 | 48.3 / 47.6 / 46.7 | 48.5 / 50.5 / 45.2 |
| Coles | 0.3 | 103.4 | 68.8 | 69.8 | 66.8 | -3.6 / -2.6 | -2.2 / -2.1 | 72.4 / 71.7 / 69.6 | 65.7 / 68.2 / 64.5 |
| Coles | 0.5 | 106.3 | 59.3 | 59.9 | 56.1 | -6.5 / -2.5 | -6.2 / -2.1 | 59.7 / 60.4 / 56.4 | 59.0 / 59.5 / 55.9 |
| Coles | 0.7 | 116.1 | 46.6 | 47.3 | 45.1 | -4.3 / -2.1 | -2.9 / -2.2 | 43.4 / 44.3 / 42.7 | 49.5 / 50.0 / 47.2 |

The products are random draws from those with full data. The settings were fixed after the first 30 Woolworths products, which had
first been run with 10 values of λ from 0.01 to 100. The other 70 Woolworths products and all 100 at Coles were run once with the
settings fixed. Scripts hundred.jl and hundred-score.jl in temp/bidding, output in temp/bidding/out/hundred.txt.

### All 18 supermarkets with the middle rule for ties, uneven lists, superseded

When several parameters tie for the most past profit, every method now takes the middle one. Before, it took the one closest to equal
weights, which is a poor choice for prices that rarely change. The rule was changed after seeing the losses at Hofer, Walmart and T&T and
was then applied to every supermarket and every method. The products are those of the tables below.

**Cost 0.3**

| Supermarket | Products | Test weeks | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing |
|---|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 108.6 | 76.8 | 77.9 | 76.0 | -2.2 / -2.2 | -0.9 / -0.7 |
| Coles | 100 | 80 | 103.4 | 68.9 | 69.8 | 66.6 | -3.8 / -2.9 | -2.7 / -2.5 |
| Billa | 30 | 249 | 14.9 | 14.6 | 15.1 | 14.4 | -2.5 / -1.5 | -0.9 / -1.0 |
| Spar | 30 | 218 | 15.6 | 15.4 | 15.8 | 15.2 | -1.5 / -1.1 | -0.7 / -0.7 |
| Hofer | 100 | 62 | 15.1 | 17.3 | 17.2 | 15.9 | -3.9 / -3.2 | -4.1 / -3.1 |
| Spar Slovenia | 100 | 61 | 18.1 | 17.9 | 18.2 | 17.8 | -2.9 / -2.4 | -0.4 / -0.6 |
| Aeon, Hong Kong | 56 | 163 | 28.6 | 27.6 | 27.7 | 28.5 | 1.8 / 1.7 | 2.3 / 1.9 |
| Watsons, Hong Kong | 100 | 162 | 41.3 | 38.2 | 37.8 | 38.9 | 2.4 / 1.2 | 1.6 / 1.2 |
| Jasons, Hong Kong | 100 | 163 | 77.6 | 59.0 | 58.5 | 59.9 | 2.0 / 2.3 | 1.3 / 1.2 |
| ParknShop, Hong Kong | 100 | 162 | 67.7 | 50.5 | 50.3 | 54.1 | 4.3 / 3.5 | 3.9 / 4.1 |
| Metro, Canada | 100 | 64 | 57.4 | 56.9 | 55.5 | 57.2 | 2.3 / 2.0 | 0.5 / 0.3 |
| Loblaws, Canada | 100 | 64 | 49.1 | 46.4 | 46.0 | 45.1 | -1.7 / -1.1 | -1.9 / -1.5 |
| No Frills, Canada | 100 | 64 | 47.3 | 44.7 | 45.6 | 45.2 | -0.4 / -0.3 | 0.6 / 0.7 |
| Voila, Canada | 100 | 64 | 47.7 | 45.2 | 45.3 | 44.0 | -1.6 / -1.3 | -1.7 / -1.2 |
| Walmart, Canada | 100 | 64 | 22.1 | 23.4 | 22.9 | 23.1 | 0.5 / 0.4 | -1.2 / -1.0 |
| Save-On-Foods, Canada | 100 | 56 | 75.3 | 69.4 | 68.5 | 68.5 | -0.1 / -0.1 | -1.5 / -1.2 |
| T&T, Canada | 100 | 64 | 42.7 | 42.9 | 43.2 | 42.0 | -2.8 / -1.9 | -2.2 / -2.0 |
| Galleria, Canada | 100 | 64 | 21.1 | 23.0 | 22.6 | 21.4 | -3.3 / -2.6 | -3.0 / -2.9 |

**Cost 0.5**

| Supermarket | Products | Test weeks | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing |
|---|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 111.2 | 66.1 | 68.4 | 64.0 | -3.6 / -4.2 | -2.1 / -2.2 |
| Coles | 100 | 80 | 106.3 | 59.5 | 59.6 | 55.8 | -6.2 / -2.8 | -7.0 / -2.5 |
| Billa | 30 | 249 | 12.8 | 11.9 | 12.1 | 11.2 | -5.0 / -3.2 | -3.8 / -3.8 |
| Spar | 30 | 218 | 13.6 | 12.5 | 12.7 | 12.1 | -1.7 / -1.2 | -1.5 / -1.0 |
| Hofer | 100 | 62 | 12.8 | 14.5 | 14.6 | 13.5 | -3.2 / -3.1 | -3.0 / -2.8 |
| Spar Slovenia | 100 | 61 | 16.2 | 13.6 | 14.0 | 14.4 | 0.4 / 0.4 | 0.9 / 0.8 |
| Aeon, Hong Kong | 56 | 163 | 23.2 | 23.2 | 23.3 | 23.7 | 0.9 / 0.7 | 1.4 / 0.9 |
| Watsons, Hong Kong | 100 | 162 | 36.3 | 35.4 | 34.9 | 35.9 | 2.1 / 1.3 | 1.0 / 1.0 |
| Jasons, Hong Kong | 100 | 163 | 68.8 | 57.0 | 56.8 | 57.8 | 2.1 / 1.8 | 1.4 / 1.5 |
| ParknShop, Hong Kong | 100 | 162 | 59.0 | 48.7 | 47.9 | 51.9 | 4.4 / 3.5 | 4.4 / 3.7 |
| Metro, Canada | 100 | 64 | 50.9 | 49.3 | 48.6 | 47.9 | -1.1 / -1.0 | -2.3 / -1.6 |
| Loblaws, Canada | 100 | 64 | 45.4 | 39.9 | 41.5 | 38.7 | -3.5 / -1.7 | -1.9 / -1.5 |
| No Frills, Canada | 100 | 64 | 44.0 | 41.2 | 41.3 | 41.3 | -0.0 / -0.0 | 0.1 / 0.1 |
| Voila, Canada | 100 | 64 | 42.9 | 38.9 | 38.4 | 36.3 | -2.9 / -2.3 | -3.7 / -2.3 |
| Walmart, Canada | 100 | 64 | 19.2 | 20.8 | 20.4 | 20.4 | 0.0 / 0.1 | -1.1 / -1.2 |
| Save-On-Foods, Canada | 100 | 56 | 70.8 | 65.9 | 65.4 | 63.4 | -3.2 / -2.3 | -3.3 / -2.5 |
| T&T, Canada | 100 | 64 | 42.4 | 40.9 | 41.7 | 41.2 | -0.6 / -0.6 | 0.4 / 0.2 |
| Galleria, Canada | 100 | 64 | 20.7 | 21.1 | 21.1 | 20.1 | -2.2 / -1.6 | -2.4 / -2.3 |

**Cost 0.7**

| Supermarket | Products | Test weeks | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing |
|---|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 115.5 | 48.3 | 49.1 | 45.5 | -3.7 / -3.7 | -4.4 / -4.1 |
| Coles | 100 | 80 | 116.1 | 46.7 | 47.3 | 44.8 | -4.9 / -2.7 | -3.6 / -3.3 |
| Billa | 30 | 249 | 10.6 | 8.0 | 8.3 | 7.2 | -5.0 / -4.9 | -4.5 / -4.5 |
| Spar | 30 | 218 | 11.2 | 8.9 | 8.5 | 8.3 | -1.0 / -0.5 | -2.4 / -1.9 |
| Hofer | 100 | 62 | 10.8 | 12.1 | 12.4 | 11.1 | -5.2 / -5.1 | -4.3 / -4.5 |
| Spar Slovenia | 100 | 61 | 13.5 | 10.1 | 9.6 | 10.2 | 0.6 / 0.4 | 0.1 / 0.1 |
| Aeon, Hong Kong | 56 | 163 | 20.8 | 20.1 | 19.8 | 19.6 | -0.8 / -0.6 | -1.6 / -1.2 |
| Watsons, Hong Kong | 100 | 162 | 32.6 | 32.3 | 31.7 | 31.5 | -0.2 / -0.3 | -1.7 / -1.5 |
| Jasons, Hong Kong | 100 | 163 | 61.2 | 52.3 | 51.1 | 51.8 | 1.2 / 1.0 | -1.1 / -1.2 |
| ParknShop, Hong Kong | 100 | 162 | 50.1 | 44.6 | 43.7 | 46.2 | 4.1 / 3.9 | 2.6 / 2.6 |
| Metro, Canada | 100 | 64 | 43.0 | 38.7 | 37.4 | 37.1 | -0.6 / -0.7 | -2.7 / -4.2 |
| Loblaws, Canada | 100 | 64 | 43.9 | 33.3 | 35.6 | 32.4 | -4.1 / -1.9 | -2.5 / -2.4 |
| No Frills, Canada | 100 | 64 | 40.9 | 37.6 | 35.7 | 34.8 | -1.3 / -0.8 | -3.2 / -2.0 |
| Voila, Canada | 100 | 64 | 40.8 | 32.4 | 31.5 | 29.8 | -2.0 / -1.5 | -3.3 / -2.5 |
| Walmart, Canada | 100 | 64 | 17.4 | 19.0 | 17.6 | 17.9 | 1.2 / 0.9 | -2.6 / -2.9 |
| Save-On-Foods, Canada | 100 | 56 | 70.4 | 55.1 | 55.5 | 54.9 | -0.7 / -0.7 | -0.3 / -0.2 |
| T&T, Canada | 100 | 64 | 44.7 | 31.8 | 31.8 | 30.2 | -2.8 / -2.5 | -1.9 / -2.6 |
| Galleria, Canada | 100 | 64 | 21.4 | 19.3 | 18.9 | 19.0 | 0.3 / 0.3 | -0.5 / -0.4 |

With both t statistics at 2 or more in size WPF11 is ahead of smoothing at 5, 6 and 5 supermarkets and behind at 3, 1 and 1 (costs 0.3,
0.5 and 0.7). ParknShop is behind at every cost. Against windowing it is ahead at 4, 7 and 9 and behind at 1, 1 and 1.

**Number of modes.** Modes are peaks of a kernel density with Silverman's bandwidth on the prices before the test. Scores at cost 0.5 over all
supermarkets, each product divided by its median price so that currencies can be added.

| Modes | 1 | 2 | 3 | 4 | 5 or more |
|---|---|---|---|---|---|
| Products | 294 | 778 | 398 | 102 | 44 |
| Smoothing | 19.9 | 37.1 | 40.2 | 38.0 | 42.2 |
| WPF11 | 18.8 | 36.2 | 40.0 | 38.6 | 42.5 |
| t over products | -3.6 | -3.7 | -0.4 | 1.1 | 0.4 |

WPF11 is ahead with 1 or 2 modes and level from 3 on. Jasons and ParknShop, where it does worst, have the most modes (3.0 and 2.9 on average,
other supermarkets 1.7 to 2.6) and the most price levels (median 8, others 2 to 5). The link is weak for single products (rank correlation 0.05) and
for supermarkets (0.27 with modes, 0.40 with price levels). WPF11 does not lose at one mode, but 88% of those products have only one or two
prices before the test, which is a fixed price and not one moving hump.

Scripts middle.jl and middle-score.jl in temp/bidding, output in temp/bidding/out/middle.txt.

### Woolworths with 30 values for every method, old parameter ranges

Windowing (30 windows from 2 weeks), smoothing (30 shares from 0.001 to 0.79) and WPF11 (30 values of λ from 0.1 to 100) each also have last week's price
and equal weights. DLBA has 30 values of ρ/ε from 0.001 to 0.4 with the same two ends and 30 radii from 0.001 to 10 dollars plus 0. W1-DRO with equal weights has
the same radii. The other tables below used 31 values of λ, 24 shares and up to 27 windows.

| Cost | Windowing | Smoothing | W1-DRO, equal weights | DLBA | WPF11 | t against windowing | t against smoothing | t against DLBA |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 76.4 | 78.1 | 100.1 | 77.5 | 76.5 | 0.2 / 0.2 | -1.9 / -1.9 | -1.1 / -1.0 |
| 0.5 | 66.1 | 68.9 | 98.1 | 66.7 | 64.0 | -2.2 / -2.2 | -4.7 / -4.3 | -2.6 / -3.2 |
| 0.7 | 48.2 | 49.3 | 98.5 | 49.4 | 45.2 | -4.7 / -3.8 | -5.1 / -4.1 | -5.9 / -3.9 |

Scripts equal-lists.jl and equal-lists-score.jl in temp/bidding, output in temp/bidding/out/equal-lists-woolworths.txt.

### All 18 supermarkets with 30 values for every method, up to 100 products, old parameter ranges

The same lists as in the Woolworths section above, without DLBA. Jasons and ParknShop use 30 products for speed. Total scores, equal weights = 100.
Ahead or behind needs both t statistics to be at least 2 in size. These replace the tables with uneven lists.

Cost 0.3.

| Supermarket | Products | Test weeks | Windowing | Smoothing | WPF11 | t against smoothing (weeks / products) | t against windowing |
|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 76.4 | 78.2 | 76.5 | -1.8 / -1.9 | 0.2 / 0.2 |
| Coles | 100 | 80 | 68.5 | 69.6 | 67.0 | -3.9 / -2.7 | -1.6 / -2.2 |
| Billa | 30 | 249 | 14.6 | 15.1 | 14.3 | -2.8 / -1.8 | -1.3 / -1.8 |
| Spar | 30 | 218 | 15.4 | 15.8 | 15.1 | -2.0 / -1.2 | -0.9 / -0.9 |
| Hofer | 100 | 62 | 17.3 | 17.1 | 15.9 | -3.9 / -3.2 | -4.0 / -3.2 |
| Spar Slovenia | 100 | 61 | 17.9 | 18.0 | 17.8 | -0.4 / -0.4 | -0.3 / -0.5 |
| Aeon | 56 | 163 | 27.7 | 27.7 | 28.5 | 1.7 / 1.7 | 1.9 / 1.6 |
| Watsons | 100 | 162 | 38.2 | 37.7 | 38.9 | 3.1 / 1.3 | 1.8 / 1.3 |
| Jasons | 30 | 163 | 63.2 | 63.2 | 64.4 | 0.9 / 1.2 | 0.9 / 1.3 |
| ParknShop | 30 | 162 | 47.8 | 46.7 | 49.9 | 2.8 / 2.1 | 1.8 / 1.7 |
| Metro | 100 | 64 | 56.8 | 55.2 | 56.9 | 2.2 / 2.0 | 0.1 / 0.1 |
| Loblaws | 100 | 64 | 46.2 | 46.4 | 45.0 | -2.0 / -1.3 | -1.4 / -1.6 |
| No Frills | 100 | 64 | 44.7 | 44.5 | 45.4 | 0.9 / 1.1 | 0.7 / 0.9 |
| Voila | 100 | 64 | 45.2 | 45.1 | 43.9 | -1.6 / -1.4 | -1.7 / -1.4 |
| Walmart | 100 | 64 | 23.4 | 23.0 | 23.2 | 0.8 / 0.8 | -0.7 / -0.7 |
| Save-On-Foods | 100 | 56 | 69.0 | 68.6 | 68.6 | 0.0 / 0.0 | -0.5 / -0.4 |
| T&T | 100 | 64 | 42.9 | 43.4 | 41.7 | -3.1 / -3.2 | -2.2 / -2.5 |
| Galleria | 100 | 64 | 23.0 | 22.6 | 21.4 | -3.0 / -2.3 | -3.1 / -2.9 |

Against smoothing ahead / level / behind [4, 12, 2], against windowing [3, 15, 0].

Cost 0.5.

| Supermarket | Products | Test weeks | Windowing | Smoothing | WPF11 | t against smoothing (weeks / products) | t against windowing |
|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 66.1 | 69.0 | 64.0 | -4.7 / -4.4 | -2.2 / -2.2 |
| Coles | 100 | 80 | 59.8 | 59.3 | 55.5 | -5.4 / -3.3 | -7.3 / -2.7 |
| Billa | 30 | 249 | 11.9 | 12.2 | 11.2 | -4.0 / -2.8 | -3.3 / -3.8 |
| Spar | 30 | 218 | 12.5 | 12.8 | 12.0 | -2.1 / -1.4 | -2.1 / -1.6 |
| Hofer | 100 | 62 | 14.5 | 14.3 | 13.5 | -2.6 / -2.4 | -3.1 / -2.6 |
| Spar Slovenia | 100 | 61 | 13.6 | 14.1 | 14.3 | 0.3 / 0.3 | 0.8 / 0.8 |
| Aeon | 56 | 163 | 23.2 | 23.1 | 23.8 | 1.5 / 1.2 | 1.6 / 1.0 |
| Watsons | 100 | 162 | 35.4 | 35.0 | 35.7 | 1.6 / 1.0 | 0.8 / 0.7 |
| Jasons | 30 | 163 | 58.6 | 59.0 | 59.6 | 0.7 / 0.5 | 1.9 / 1.2 |
| ParknShop | 30 | 162 | 46.2 | 45.4 | 47.8 | 2.3 / 2.3 | 1.3 / 1.9 |
| Metro | 100 | 64 | 49.3 | 48.5 | 48.0 | -0.6 / -0.7 | -2.3 / -1.6 |
| Loblaws | 100 | 64 | 39.9 | 41.1 | 39.0 | -2.9 / -1.5 | -1.5 / -1.2 |
| No Frills | 100 | 64 | 41.1 | 41.4 | 41.1 | -0.3 / -0.2 | 0.0 / 0.0 |
| Voila | 100 | 64 | 38.6 | 38.3 | 36.5 | -2.7 / -2.1 | -3.1 / -2.0 |
| Walmart | 100 | 64 | 20.8 | 20.3 | 20.5 | 0.6 / 0.7 | -0.8 / -1.0 |
| Save-On-Foods | 100 | 56 | 65.9 | 65.3 | 63.5 | -3.1 / -1.9 | -3.4 / -2.4 |
| T&T | 100 | 64 | 40.9 | 41.1 | 40.8 | -0.4 / -0.4 | -0.2 / -0.2 |
| Galleria | 100 | 64 | 21.1 | 20.8 | 20.1 | -1.4 / -1.2 | -2.3 / -2.2 |

Against smoothing ahead / level / behind [5, 12, 1], against windowing [7, 11, 0].

Cost 0.7.

| Supermarket | Products | Test weeks | Windowing | Smoothing | WPF11 | t against smoothing (weeks / products) | t against windowing |
|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 48.2 | 49.8 | 45.2 | -5.2 / -4.3 | -4.7 / -3.8 |
| Coles | 100 | 80 | 47.0 | 46.8 | 45.0 | -4.4 / -2.4 | -3.9 / -3.1 |
| Billa | 30 | 249 | 8.0 | 8.3 | 7.2 | -5.1 / -4.7 | -4.6 / -4.4 |
| Spar | 30 | 218 | 8.8 | 8.4 | 8.4 | 0.1 / 0.1 | -1.5 / -1.0 |
| Hofer | 100 | 62 | 12.1 | 12.3 | 10.9 | -4.9 / -4.4 | -4.7 / -4.9 |
| Spar Slovenia | 100 | 61 | 10.1 | 8.9 | 10.3 | 1.1 / 0.7 | 0.2 / 0.2 |
| Aeon | 56 | 163 | 20.1 | 19.8 | 19.3 | -1.6 / -1.4 | -2.3 / -1.9 |
| Watsons | 100 | 162 | 32.4 | 31.6 | 31.5 | -0.2 / -0.2 | -1.9 / -1.5 |
| Jasons | 30 | 163 | 51.8 | 50.8 | 51.3 | 0.6 / 0.4 | -0.8 / -0.8 |
| ParknShop | 30 | 162 | 42.5 | 42.2 | 44.2 | 1.8 / 1.7 | 1.5 / 2.1 |
| Metro | 100 | 64 | 38.7 | 37.0 | 37.0 | 0.1 / 0.2 | -2.9 / -4.0 |
| Loblaws | 100 | 64 | 33.3 | 35.5 | 32.6 | -3.0 / -1.7 | -1.4 / -1.4 |
| No Frills | 100 | 64 | 37.7 | 35.4 | 35.1 | -0.5 / -0.3 | -2.9 / -1.9 |
| Voila | 100 | 64 | 32.6 | 31.0 | 29.8 | -1.5 / -1.2 | -3.3 / -2.6 |
| Walmart | 100 | 64 | 19.1 | 17.5 | 18.1 | 1.9 / 1.8 | -2.5 / -2.8 |
| Save-On-Foods | 100 | 56 | 55.1 | 55.7 | 54.5 | -1.2 / -1.5 | -0.8 / -0.7 |
| T&T | 100 | 64 | 31.7 | 31.5 | 30.1 | -3.2 / -1.9 | -2.0 / -2.4 |
| Galleria | 100 | 64 | 19.3 | 19.3 | 19.1 | -0.3 / -0.5 | -0.3 / -0.2 |

Against smoothing ahead / level / behind [4, 14, 0], against windowing [8, 10, 0].

Scripts equal-lists.jl and equal-lists-table.jl in temp/bidding, output in temp/bidding/out/equal-lists-table.txt.

The smoothing column and its t statistics were corrected on 17 December. Smoothing's values had been listed out of order, which moved the middle of its ties
(smoothing-order.jl, output in temp/bidding/out/smoothing-order.txt).

### Parameter ranges of the current best setup

Window size ⌈LogRange(1, T; 30)⌉, smoothing {0} ∪ LogRange(1e-3, 1; 30), ρ/ε {0} ∪ LogRange(1e-3, 1; 30), radius p({0} ∪ LogRange(1e-3, 1; 30)) and λ {0} ∪ LogRange(1, 1e3; 30)/p ∪ {∞}.
p is the median price of the product over the first quarter of the weeks. Thirty products at Woolworths and Watsons, equal weights = 100.

| Supermarket | Cost | Windowing | Smoothing | DLBA | WPF11, λ over price | WPF11, λ from 0.1 to 100 (0.01 to 10 at Watsons) | t between the last two (weeks / products) |
|---|---|---|---|---|---|---|---|
| Woolworths | 0.3 | 72.8 | 75.4 | 74.7 | 73.7 | 73.8 | -0.2 / -0.1 |
| Woolworths | 0.5 | 66.1 | 70.6 | 67.1 | 65.3 | 64.1 | 1.1 / 0.9 |
| Woolworths | 0.7 | 51.6 | 52.2 | 53.0 | 47.5 | 47.5 | -0.1 / 0.0 |
| Watsons | 0.3 | 32.8 | 33.2 | 33.3 | 33.7 | 33.9 | -0.8 / -0.9 |
| Watsons | 0.5 | 31.7 | 31.6 | 31.8 | 32.0 | 31.7 | 0.6 / 0.8 |
| Watsons | 0.7 | 27.3 | 26.9 | 27.2 | 26.8 | 27.4 | -1.5 / -1.1 |

### Current best, 30 products of every supermarket

Total scores, equal weights = 100. Seven solves at ParknShop and one at Walmart failed and used equal weights.

Cost 0.3.

| Supermarket | Test weeks | Windowing | Smoothing | WPF11 | t against smoothing (weeks / products) | t against windowing |
|---|---|---|---|---|---|---|
| Woolworths | 80 | 72.8 | 75.4 | 73.7 | -0.8 / -1.2 | 0.5 / 0.3 |
| Coles | 80 | 69.5 | 69.4 | 66.9 | -1.5 / -1.9 | -1.8 / -1.1 |
| Billa | 249 | 14.6 | 15.0 | 14.2 | -2.4 / -1.6 | -1.5 / -1.9 |
| Spar | 218 | 15.5 | 15.9 | 15.2 | -1.9 / -1.1 | -0.8 / -0.7 |
| Hofer | 62 | 16.3 | 15.9 | 15.5 | -2.1 / -2.2 | -1.7 / -1.7 |
| Spar Slovenia | 61 | 16.4 | 17.0 | 15.7 | -2.5 / -1.8 | -2.2 / -2.2 |
| Aeon | 163 | 28.2 | 27.8 | 28.4 | 1.0 / 1.1 | 0.6 / 0.8 |
| Watsons | 162 | 32.8 | 33.2 | 33.7 | 0.5 / 0.3 | 1.1 / 0.8 |
| Jasons | 163 | 63.4 | 63.4 | 64.4 | 0.9 / 1.2 | 0.9 / 1.0 |
| ParknShop | 162 | 46.9 | 47.2 | 49.7 | 2.1 / 1.8 | 2.2 / 2.6 |
| Metro | 64 | 61.2 | 57.7 | 60.4 | 1.9 / 1.8 | -0.8 / -0.3 |
| Loblaws | 64 | 48.9 | 48.0 | 45.7 | -1.6 / -0.8 | -2.4 / -1.2 |
| No Frills | 64 | 49.0 | 48.8 | 51.2 | 2.2 / 1.2 | 1.9 / 1.3 |
| Voila | 64 | 50.1 | 49.5 | 49.7 | 0.2 / 0.2 | -0.2 / -0.3 |
| Walmart | 64 | 24.7 | 23.9 | 24.6 | 1.2 / 1.3 | -0.2 / -0.2 |
| Save-On-Foods | 56 | 74.0 | 72.3 | 73.2 | 0.7 / 0.6 | -0.6 / -0.5 |
| T&T | 64 | 43.2 | 44.1 | 41.4 | -2.3 / -1.9 | -2.0 / -1.5 |
| Galleria | 64 | 26.6 | 26.3 | 25.5 | -1.3 / -0.6 | -2.0 / -1.8 |

Against smoothing ahead / level / behind [1, 17, 0], against windowing [1, 16, 1].

Cost 0.5.

| Supermarket | Test weeks | Windowing | Smoothing | WPF11 | t against smoothing (weeks / products) | t against windowing |
|---|---|---|---|---|---|---|
| Woolworths | 80 | 66.1 | 70.6 | 65.3 | -3.5 / -3.0 | -0.6 / -0.7 |
| Coles | 80 | 54.4 | 56.0 | 52.7 | -2.6 / -2.5 | -2.3 / -2.0 |
| Billa | 249 | 11.9 | 12.2 | 11.2 | -4.8 / -2.8 | -3.8 / -4.0 |
| Spar | 218 | 12.6 | 12.9 | 12.1 | -2.1 / -1.4 | -1.7 / -1.4 |
| Hofer | 62 | 13.6 | 13.3 | 13.3 | 0.1 / 0.1 | -0.5 / -0.5 |
| Spar Slovenia | 61 | 12.2 | 13.0 | 11.7 | -2.1 / -1.5 | -3.1 / -2.3 |
| Aeon | 163 | 23.1 | 23.1 | 23.3 | 0.5 / 0.7 | 0.6 / 0.7 |
| Watsons | 162 | 31.7 | 31.6 | 32.0 | 0.5 / 0.2 | 0.4 / 0.2 |
| Jasons | 163 | 58.5 | 58.7 | 60.0 | 1.9 / 1.8 | 2.9 / 2.8 |
| ParknShop | 162 | 45.9 | 45.3 | 48.3 | 2.5 / 2.4 | 1.9 / 2.3 |
| Metro | 64 | 52.8 | 52.6 | 50.2 | -2.5 / -1.5 | -2.8 / -1.3 |
| Loblaws | 64 | 40.4 | 41.0 | 39.6 | -0.9 / -1.1 | -0.7 / -0.8 |
| No Frills | 64 | 47.7 | 46.7 | 47.1 | 0.3 / 0.3 | -0.4 / -0.4 |
| Voila | 64 | 47.3 | 46.5 | 43.2 | -2.3 / -1.6 | -2.8 / -1.5 |
| Walmart | 64 | 23.7 | 23.0 | 23.4 | 0.6 / 0.8 | -0.6 / -0.8 |
| Save-On-Foods | 56 | 73.3 | 73.7 | 70.9 | -1.6 / -1.5 | -2.1 / -1.7 |
| T&T | 64 | 43.4 | 45.0 | 43.6 | -1.6 / -1.1 | 0.2 / 0.3 |
| Galleria | 64 | 24.1 | 23.9 | 23.2 | -1.7 / -2.0 | -2.4 / -2.6 |

Against smoothing ahead / level / behind [3, 14, 1], against windowing [4, 13, 1].

Cost 0.7.

| Supermarket | Test weeks | Windowing | Smoothing | WPF11 | t against smoothing (weeks / products) | t against windowing |
|---|---|---|---|---|---|---|
| Woolworths | 80 | 51.6 | 52.2 | 47.5 | -3.6 / -3.2 | -2.9 / -2.1 |
| Coles | 80 | 50.3 | 50.1 | 48.8 | -1.5 / -1.5 | -1.9 / -2.1 |
| Billa | 249 | 8.0 | 8.2 | 7.2 | -5.1 / -4.2 | -4.5 / -4.5 |
| Spar | 218 | 8.8 | 8.4 | 8.4 | 0.0 / 0.0 | -1.6 / -1.1 |
| Hofer | 62 | 11.9 | 11.9 | 11.0 | -2.5 / -1.6 | -2.7 / -1.6 |
| Spar Slovenia | 61 | 8.1 | 8.1 | 7.4 | -2.9 / -2.1 | -2.8 / -2.2 |
| Aeon | 163 | 19.2 | 19.1 | 18.9 | -0.7 / -0.7 | -1.0 / -0.9 |
| Watsons | 162 | 27.3 | 26.9 | 26.8 | -0.2 / -0.2 | -0.7 / -1.0 |
| Jasons | 163 | 51.7 | 51.1 | 52.0 | 1.2 / 0.6 | 0.4 / 0.3 |
| ParknShop | 162 | 43.7 | 42.8 | 44.2 | 1.1 / 1.2 | 0.4 / 0.5 |
| Metro | 64 | 40.9 | 38.7 | 39.8 | 1.3 / 1.2 | -1.3 / -1.1 |
| Loblaws | 64 | 27.7 | 29.8 | 27.3 | -2.5 / -1.7 | -0.8 / -0.6 |
| No Frills | 64 | 44.5 | 39.9 | 40.7 | 0.7 / 1.0 | -3.6 / -1.7 |
| Voila | 64 | 41.5 | 40.5 | 38.0 | -2.1 / -1.7 | -2.8 / -1.9 |
| Walmart | 64 | 21.7 | 19.3 | 20.6 | 2.0 / 1.6 | -1.7 / -1.1 |
| Save-On-Foods | 56 | 59.8 | 59.1 | 60.4 | 0.7 / 0.9 | 0.4 / 0.5 |
| T&T | 64 | 30.9 | 31.6 | 29.6 | -2.3 / -2.2 | -2.0 / -2.1 |
| Galleria | 64 | 19.8 | 19.5 | 19.1 | -1.0 / -1.0 | -1.1 / -1.4 |

Against smoothing ahead / level / behind [4, 14, 0], against windowing [4, 14, 0].

Scripts price-grids.jl, price-grids-table.jl and grids-old-new.jl in temp/bidding.

### Constant λ on 1,616 products at 18 supermarkets

Dom chose the constant λ over a varying λ_t on 17 December 2026. This is the current best setup on up to 100 random products per supermarket (30 at Billa and Spar Austria, 56 at Aeon). The first 30 are the products of
the current best and the other 1,076 are new to these grids. Equal weights are 100.

Cost 0.3.

| Supermarket | Previous price | Windowing | Smoothing | Similar weeks | WPF11 |
|---|---|---|---|---|---|
| Woolworths | 108.6 | 76.5 | 78.5 | 72.0 | 76.1 |
| Coles | 103.4 | 69.2 | 69.7 | 60.5 | 66.4 |
| Hofer | 15.1 | 17.3 | 17.1 | 19.6 | 16.2 |
| Spar Slovenia | 18.1 | 17.9 | 18.0 | 23.2 | 17.9 |
| Billa | 14.9 | 14.6 | 15.0 | 14.9 | 14.2 |
| Spar Austria | 15.6 | 15.5 | 15.9 | 17.5 | 15.2 |
| Metro | 57.4 | 56.9 | 55.2 | 60.7 | 56.6 |
| Loblaws | 49.1 | 46.5 | 46.1 | 49.8 | 45.1 |
| No Frills | 47.3 | 44.8 | 45.5 | 48.8 | 45.2 |
| Voila | 47.7 | 45.1 | 45.0 | 46.7 | 44.7 |
| Walmart | 22.1 | 23.4 | 22.9 | 30.1 | 23.1 |
| Save-On-Foods | 75.3 | 68.9 | 68.4 | 73.8 | 68.5 |
| T&T | 42.7 | 43.0 | 43.3 | 47.9 | 42.3 |
| Galleria | 21.1 | 23.0 | 22.4 | 24.7 | 21.4 |
| Aeon | 28.6 | 27.8 | 27.3 | 31.6 | 28.3 |
| Watsons | 41.3 | 38.2 | 37.7 | 42.1 | 38.8 |
| ParknShop | 67.7 | 50.3 | 50.4 | 55.7 | 54.4 |
| Jasons | 77.6 | 58.7 | 58.5 | 64.1 | 60.0 |
| Mean | 47.4 | 41.0 | 40.9 | 43.5 | 40.8 |

Cost 0.5.

| Supermarket | Previous price | Windowing | Smoothing | Similar weeks | WPF11 |
|---|---|---|---|---|---|
| Woolworths | 111.2 | 66.3 | 69.0 | 63.0 | 64.3 |
| Coles | 106.3 | 59.5 | 59.4 | 56.5 | 55.6 |
| Hofer | 12.8 | 14.5 | 14.3 | 16.6 | 13.9 |
| Spar Slovenia | 16.2 | 13.6 | 14.0 | 17.8 | 14.4 |
| Billa | 12.8 | 11.9 | 12.2 | 12.1 | 11.2 |
| Spar Austria | 13.6 | 12.6 | 12.9 | 14.5 | 12.1 |
| Metro | 50.9 | 49.3 | 48.6 | 53.0 | 48.1 |
| Loblaws | 45.4 | 39.9 | 41.1 | 44.9 | 38.8 |
| No Frills | 44.0 | 41.3 | 41.3 | 44.7 | 41.1 |
| Voila | 42.9 | 38.9 | 38.4 | 39.5 | 36.3 |
| Walmart | 19.2 | 20.8 | 20.3 | 26.5 | 20.5 |
| Save-On-Foods | 70.8 | 65.7 | 65.8 | 69.6 | 63.8 |
| T&T | 42.4 | 40.9 | 41.0 | 46.7 | 41.0 |
| Galleria | 20.7 | 21.1 | 20.8 | 23.1 | 20.1 |
| Aeon | 23.2 | 23.6 | 23.5 | 26.3 | 23.7 |
| Watsons | 36.3 | 35.2 | 34.9 | 37.1 | 35.8 |
| ParknShop | 59.0 | 48.6 | 48.2 | 52.8 | 51.9 |
| Jasons | 68.8 | 56.9 | 56.4 | 61.7 | 57.9 |
| Mean | 44.3 | 36.7 | 36.8 | 39.2 | 36.1 |

Cost 0.7.

| Supermarket | Previous price | Windowing | Smoothing | Similar weeks | WPF11 |
|---|---|---|---|---|---|
| Woolworths | 115.5 | 48.2 | 49.3 | 49.5 | 45.3 |
| Coles | 116.1 | 46.8 | 46.9 | 46.8 | 44.7 |
| Hofer | 10.8 | 12.1 | 12.2 | 14.6 | 11.3 |
| Spar Slovenia | 13.5 | 10.1 | 8.9 | 12.4 | 10.4 |
| Billa | 10.6 | 8.0 | 8.2 | 8.9 | 7.2 |
| Spar Austria | 11.2 | 8.8 | 8.4 | 9.8 | 8.4 |
| Metro | 43.0 | 38.8 | 37.2 | 41.2 | 37.1 |
| Loblaws | 43.9 | 33.3 | 35.4 | 39.0 | 32.1 |
| No Frills | 40.9 | 37.6 | 35.8 | 41.3 | 34.7 |
| Voila | 40.8 | 32.4 | 31.1 | 34.9 | 30.2 |
| Walmart | 17.4 | 19.0 | 17.5 | 22.5 | 18.0 |
| Save-On-Foods | 70.4 | 55.1 | 54.9 | 61.2 | 54.8 |
| T&T | 44.7 | 31.8 | 31.2 | 38.7 | 30.5 |
| Galleria | 21.4 | 19.3 | 19.0 | 21.4 | 19.2 |
| Aeon | 20.8 | 20.2 | 19.7 | 22.7 | 19.4 |
| Watsons | 32.6 | 32.4 | 31.7 | 33.3 | 31.3 |
| ParknShop | 50.1 | 44.8 | 44.2 | 47.2 | 46.1 |
| Jasons | 61.2 | 52.3 | 51.1 | 54.9 | 52.0 |
| Mean | 42.5 | 30.6 | 30.1 | 33.3 | 29.6 |

Supermarkets where WPF11 is clearly ahead, level and clearly behind (both t statistics at least 2 in size).

| Against | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Previous price | 6/10/2 | 8/8/2 | 11/6/1 |
| Windowing | 3/14/1 | 6/11/1 | 9/8/1 |
| Smoothing | 3/13/2 | 5/11/2 | 4/13/1 |
| Similar weeks | 11/6/1 | 14/4/0 | 14/4/0 |

The mean gap to smoothing is -0.13, -0.65 and -0.55 (t over supermarkets -0.4, -1.4 and -1.6) and to windowing -0.17, -0.55 and -1.02 (t -0.5, -1.5 and -4.0). On the new products alone the gaps to smoothing are
-0.03, -0.45 and -0.56. Means in the first and second half of the test are 41.9 and 40.0, 36.8 and 35.7, and 30.2 and 29.2 for WPF11 against 42.1 and 40.0, 37.6 and 36.3, and 31.2 and 29.5 for smoothing. ParknShop is
clearly behind at every cost. Scripts constant-more.jl and constant-all.jl in temp/bidding, output in temp/bidding/out/constant-all.txt.

### Seven more supermarkets, 25 in all (18 December)

We added Konzum, Lidl and Kaufland in Croatia (cijene.dev daily archives from 17 May 2025, one day a week, the price charged by the most stores), Wellcome in Hong Kong (from 30 April 2022, after the gap in its files), Walmart store CA_1 in California (M5 data from January 2014, weekly average prices) and Econsave and Mydin in Malaysia (PriceCatcher survey prices of about 170 essentials from January 2022, the price recorded at the most stores). Each chain uses the same full-data rule and 100 random products, scored with the same constant λ setup (2,316 products in all). Scores of the 18 earlier supermarkets are unchanged.

WPF11 against smoothing on the seven new chains (scores at cost 0.3, 0.5 and 0.7, lower is better)

| Supermarket | WPF11 | Smoothing | Against smoothing |
|---|---|---|---|
| Konzum | 51.5 / 56.6 / 40.2 | 52.1 / 57.3 / 42.0 | level at all three |
| Lidl Croatia | 20.0 / 15.8 / 14.2 | 20.9 / 16.2 / 14.9 | ahead at 0.3 and 0.7, level at 0.5 (one t just under 2) |
| Kaufland Croatia | 49.7 / 38.5 / 21.5 | 52.7 / 41.2 / 20.3 | ahead at 0.3, level otherwise |
| Walmart US | 5.0 / 4.1 / 3.4 | 5.9 / 4.9 / 4.4 | ahead at all three (prices barely move) |
| Wellcome | 57.9 / 57.1 / 47.7 | 56.7 / 56.5 / 47.6 | level at all three |
| Econsave | 50.7 / 46.8 / 42.6 | 47.1 / 43.9 / 40.6 | behind at all three |
| Mydin | 43.4 / 39.3 / 35.2 | 40.2 / 37.2 / 33.9 | behind at all three |

All 25 supermarkets: mean scores WPF11 40.5 / 36.4 / 29.5, smoothing 40.5 / 36.8 / 29.8, windowing 40.6 / 36.7 / 30.5, last week's price 46.9 / 44.0 / 43.0, similar weeks 43.3 / 39.2 / 33.1. Against smoothing WPF11 is clearly ahead at 6, level at 15 and behind at 4 supermarkets at costs 0.3 and 0.5, and 6, 16 and 3 at cost 0.7. Against windowing it is 4/18/3, 7/16/2 and 11/13/1 (gap at 0.7 −0.98, t −4.7 over supermarkets). Output in temp/bidding/out/constant-all-25.txt.

By region, counting each supermarket at each of the three costs against smoothing (eight countries)

| Region | Supermarkets | Ahead | Level | Behind |
|---|---|---|---|---|
| Australia | 2 | 6 | 0 | 0 |
| Europe (Austria, Slovenia, Croatia) | 7 | 7 | 14 | 0 |
| North America (Canada, US) | 9 | 5 | 22 | 0 |
| Asia (Hong Kong, Malaysia) | 7 | 0 | 10 | 11 |
| All | 25 | 18 | 46 | 11 |

WPF11 is never clearly behind smoothing outside Asia, and never clearly ahead in Asia.

### Without the Asian supermarkets (18 December)

Dom chose to drop the seven Hong Kong and Malaysian supermarkets, since WPF11 loses almost only there. The choice was made after seeing the results, so the paper should say so (and could report the Asian results in an appendix). Scores of the 18 remaining supermarkets are unchanged from the 25-supermarket run.

| Method | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Last week's price | 43.6 | 42.0 | 42.4 |
| Windowing | 38.5 | 34.1 | 27.0 |
| Smoothing | 38.6 | 34.4 | 26.5 |
| Similar weeks | 40.7 | 36.3 | 29.7 |
| WPF11 | 37.7 | 33.1 | 25.7 |

Against smoothing WPF11 is clearly ahead at 6, level at 12 and behind at none of the 18 supermarkets at every cost, with lower scores at 15, 15 and 13 of them (gap −0.86, −1.25 and −0.80, t over supermarkets −3.3, −3.8 and −2.4). Against windowing the gaps are −0.74, −1.02 and −1.28 (t −4.2, −3.7 and −5.9).

### Every product on the HPC, Billa and Spar from May 2023 (18 December)

Dom wants the current best setup run on every product of the 25 supermarkets on CX3. Two changes were made before running it, with no results seen yet.

**Billa and Spar start on 20 May 2023.** Dom chose this before the run. Before mid-May 2023 the Billa and Spar histories in the heisse-preise file come from Dossier and another tracker and could not be checked. The site's own daily records start on 15 May 2023 at both chains (Hofer's first record is 18 May), so the weekly series start on the first Saturday after that. This also puts Billa and Spar in the same years as Hofer and Spar Slovenia and makes WPF22 affordable. The products follow the same full-data rule as before over the shorter window (a first price by 12 June 2023 and still on sale at the end). Every product of the 2017 files that is still in the new ones has the same prices in the shared weeks. The rule still leaves out a product with a zero or missing price anywhere in its history, which drops 12 Billa products whose only bad record is before May 2023. The files were made by source/pricing/prices-from-changes.py with START = 2023-05-15, and new random lists by new-chains/make-lists.jl. The old files are kept as joint/billa-from-2017.tsv and joint/spar-from-2017.tsv (lists out/hundred-billa-from-2017.jls and out/hundred-spar-from-2017.jls). Saved runs at Billa and Spar, including those in price-grids/, used the old files.

**Same missing-week rule at every supermarket.** Dom asked for the data sets to be made fair with each other and chose this rule. Every supermarket now uses calendar weeks ending on a Saturday. A week where the chain has no record at all is unobserved, and a missing price takes the last price. Each supermarket keeps its longest stretch of weeks with at most four unobserved weeks in a row. A product needs a price in the first and the last four weeks of that stretch and in at least 90% of its observed weeks. For the supermarkets with files of price changes, every observed week has the price in force, so only the stretch matters. Before this, the change files and the Hong Kong and Malaysian files dropped unobserved weeks, so the next week there could be a month later. Canada and Croatia counted unobserved weeks against every product. The builders are source/pricing/prices-from-changes.py, prices-hong-kong.py and prices-canada.py and source/pricing/prices-wellcome.py and prices-croatia.py. Every product in both the old and the new files has the same prices on the weeks both have, and a filled week repeats the week before.

Changes from the files this work started with (84,189 products):

| Supermarket | Before | Now |
|---|---|---|
| Billa | 2,419 products, about 500 weeks from 2017 | 5,742 products, 184 to 187 weeks from May 2023 (2 filled weeks) |
| Spar | 1,853 products, about 440 weeks from 2017 | 10,826 products, 82 to 85 weeks, May 2023 to 28 December 2024, before 19 unobserved weeks |
| Coles, Woolworths | 161 to 165 weeks | same products, 163 to 167 weeks (2 filled weeks in January 2025) |
| Aeon, Watsons, ParknShop | 56, 137 and 985 products from 6 June 2020 | 57, 134 and 993 products from 1 August 2020, after the first file and 7 unobserved weeks (7 filled weeks) |
| Jasons | 559 products from June 2020 | 681 products from 31 October 2020, after a gap of its own (7 filled weeks) |
| Wellcome | 839 products | same products, 7 filled weeks |
| Kaufland | 14,690 products | 14,771 products (2 unobserved weeks no longer count against products) |
| Galleria, Loblaws, Metro, No Frills, Save-On-Foods, T&T, Voila | 3,651, 6,006, 3,229, 4,857, 6,087, 2,840 and 7,552 products | 3,933, 6,134, 3,338, 4,896, 6,136, 2,882 and 7,582 products, same weeks |
| Walmart | 1,807 products over 131 weeks from June 2024, with 7 weeks (16 August to 27 September 2025) filled | 3,765 products over 60 to 63 weeks from 4 October 2025, the longer side of that gap |
| Hofer, Spar Slovenia, Konzum, Lidl, Walmart US, Econsave, Mydin | | unchanged |

All 25 supermarkets now have 99,331 products. The old files are kept as joint/*-from-2017.tsv (Billa, Spar), *-dropped-weeks.tsv (Coles, Woolworths, Hong Kong, Wellcome) and *-missing-weeks-counted.tsv (Kaufland, Canada), and their lists as out/hundred-*-before-calendar-weeks.jls. New lists were made with new-chains/make-lists.jl. Saved runs at these supermarkets used the old files. Products whose price never changes are kept, as they add nothing to any score.

**No equal weights when a WPF solve fails.** Earlier runs quietly used equal weights when every retry of the interior-point solver failed (7 of the WPF11 solves at ParknShop's 30 products, all on one product at λp of about 500 to 800 with about 100 runs of prices). every-product.jl now solves such a problem with Ipopt (source/pricing/ipopt-WPF.jl, the same problem as counted_WPF), which solves all 7 in under 0.3 seconds each, and uses the weights of the next smaller λ only if Ipopt fails too. On ordinary problems Ipopt matches the interior-point weights to 1e-6. Every solve that needs Ipopt or the neighbouring λ is saved with its product, week and λ.

**DLBA tuned inside the job.** source/pricing/dlba-tuned.jl solves DLBA W1 and DLBA W2 over every ratio, radius and cost for one product, tunes them as price-grids-score.jl does, and saves only the tuned profits and the chosen ratio and radius. On every product that is about 200 MB rather than about 190 GB. On the 30 saved products at Hofer, Woolworths and Coles its DLBA W2 profits and choices are the same as the full grids of refine-run.jl, and its DLBA W1 scores at Woolworths are those of the table above (74.7, 67.1 and 53.0).

**The job.** source/pricing/every-product.jl runs every method on a block of products and saves only tuned results (profits of each method, chosen parameters and every fallback solve), about 1 GB in all. On the 30 saved products at Hofer it gives exactly the saved profits and the scores of the table above, and blocks of rows join correctly in source/pricing/every-product-score.jl, which scores all eight methods with t of WPF11 and WPF22 against each, means over all 25 and over the 18 without Asia, and counts of fallback solves. source/pricing/every-product-jobs.jl splits the products into 604 blocks of about an hour on one CX3 core each (595 core hours in all, ParknShop 75, Billa 72, Jasons 45), in every-product-jobs.txt for the array every-product.pbs (one core and one thread, 4 GB, 4 hours each). A first run with 104 blocks of 8 threaded cores was stopped on 18 Dec. source/pricing/every-product-submit.sh uploads the files and submits the array and the scoring that waits for it.

**Faster WPF solver (18 Dec).** WPF22 took 93% of the job time, and factorizing the (2T + 1) × (2T + 1) normal equations took 44% of each solve. The flow-in block of that matrix is diagonal, so source/interior-point-WPF-weights.jl now eliminates it and factorizes only the (T + 1) × (T + 1) Schur complement. counted_WPF in source/pricing/counted-WPF.jl calls the same solver, so every script uses it. WPF22 solves take 0.35 of the old time at 80 to 330 past weeks. Weights match the old solver to 3e-10 on 2,520 pricing solves and to 4e-8 on 1,755 random paper-style solves (only 5 above 1e-9, where the old solver is itself as far from a tighter solve). Tuned profits and parameter choices of every method are identical on Hofer rows 1–40 and Billa rows 1–16. The old solver files are in temp/solver-before-schur. On the laptop the whole job is about 260 core hours with the new solver, and without WPF22 about 80 to 100 (DLBA 71%, WPF11 26%), or 7 to 8 hours on 12 processes.

### More methods on the 12 quick supermarkets

Same products, weeks and tuning as the current best. Billa, Spar and the Hong Kong chains are left out for time, so these averages do not describe all 18 supermarkets.
DLBA W2 has the weights 1 - h age^2 cut off at zero and an exact price (each candidate solves a cubic), checked against a linear program to 1e-7. Its tuning picks radius 0 in at
least 99% of weeks. Most common price charges the price seen most often in the last s weeks. Similar weeks weights each past week by exp(-|previous price - current price| / h).

Cost 0.3.

| Supermarket | Previous price | Windowing | Smoothing | WPF11 | DLBA W2 | Most common price | Similar weeks |
|---|---|---|---|---|---|---|---|
| Woolworths | 96.3 | 72.8 | 75.4 | 73.7 | 74.4 | 82.1 | 65.9 |
| Coles | 116.8 | 69.5 | 69.4 | 66.9 | 70.3 | 72.3 | 55.9 |
| Hofer | 14.1 | 16.3 | 15.9 | 15.5 | 15.9 | 15.7 | 17.9 |
| Spar Slovenia | 21.8 | 16.4 | 17.0 | 15.7 | 16.1 | 17.3 | 19.3 |
| Metro | 61.2 | 61.2 | 57.7 | 60.4 | 58.6 | 62.5 | 60.8 |
| Loblaws | 53.6 | 48.9 | 48.0 | 45.7 | 49.7 | 48.5 | 52.0 |
| No Frills | 54.5 | 49.0 | 48.8 | 51.2 | 50.1 | 55.1 | 52.3 |
| Voila | 53.5 | 50.1 | 49.5 | 49.7 | 48.9 | 51.2 | 50.4 |
| Walmart | 23.1 | 24.7 | 23.9 | 24.6 | 24.0 | 24.2 | 31.5 |
| Save-On-Foods | 88.7 | 74.0 | 72.3 | 73.2 | 75.3 | 84.6 | 73.4 |
| T&T | 41.7 | 43.2 | 44.1 | 41.4 | 42.6 | 41.7 | 49.8 |
| Galleria | 26.8 | 26.6 | 26.3 | 25.5 | 26.3 | 25.9 | 28.3 |
| Mean | 54.33 | 46.04 | 45.69 | 45.30 | 46.03 | 48.43 | 46.47 |

Cost 0.5.

| Supermarket | Previous price | Windowing | Smoothing | WPF11 | DLBA W2 | Most common price | Similar weeks |
|---|---|---|---|---|---|---|---|
| Woolworths | 88.8 | 66.1 | 70.6 | 65.3 | 66.5 | 66.3 | 61.0 |
| Coles | 117.2 | 54.4 | 56.0 | 52.7 | 54.0 | 57.4 | 48.9 |
| Hofer | 11.8 | 13.6 | 13.3 | 13.3 | 13.3 | 13.1 | 15.1 |
| Spar Slovenia | 18.6 | 12.2 | 13.0 | 11.7 | 12.7 | 13.0 | 15.4 |
| Metro | 53.0 | 52.8 | 52.6 | 50.2 | 52.6 | 54.5 | 53.4 |
| Loblaws | 50.2 | 40.4 | 41.0 | 39.6 | 41.9 | 43.8 | 49.1 |
| No Frills | 54.0 | 47.7 | 46.7 | 47.1 | 47.8 | 52.4 | 49.1 |
| Voila | 51.1 | 47.3 | 46.5 | 43.2 | 47.3 | 46.8 | 46.1 |
| Walmart | 21.5 | 23.7 | 23.0 | 23.4 | 23.9 | 23.0 | 30.7 |
| Save-On-Foods | 81.0 | 73.3 | 73.7 | 70.9 | 73.5 | 77.0 | 72.7 |
| T&T | 42.8 | 43.4 | 45.0 | 43.6 | 45.2 | 42.5 | 50.9 |
| Galleria | 26.1 | 24.1 | 23.9 | 23.2 | 23.7 | 24.2 | 26.0 |
| Mean | 51.33 | 41.58 | 42.12 | 40.35 | 41.87 | 42.83 | 43.20 |

Cost 0.7.

| Supermarket | Previous price | Windowing | Smoothing | WPF11 | DLBA W2 | Most common price | Similar weeks |
|---|---|---|---|---|---|---|---|
| Woolworths | 83.4 | 51.6 | 52.2 | 47.5 | 51.4 | 54.0 | 50.9 |
| Coles | 134.0 | 50.3 | 50.1 | 48.8 | 50.1 | 53.1 | 48.0 |
| Hofer | 10.2 | 11.9 | 11.9 | 11.0 | 11.7 | 11.7 | 14.0 |
| Spar Slovenia | 14.6 | 8.1 | 8.1 | 7.4 | 8.0 | 8.5 | 10.6 |
| Metro | 44.1 | 40.9 | 38.7 | 39.8 | 39.7 | 43.3 | 42.3 |
| Loblaws | 44.0 | 27.7 | 29.8 | 27.3 | 28.3 | 32.9 | 33.9 |
| No Frills | 55.1 | 44.5 | 39.9 | 40.7 | 41.8 | 49.2 | 45.0 |
| Voila | 52.5 | 41.5 | 40.5 | 38.0 | 41.7 | 44.8 | 43.9 |
| Walmart | 20.4 | 21.7 | 19.3 | 20.6 | 21.1 | 23.5 | 26.6 |
| Save-On-Foods | 72.9 | 59.8 | 59.1 | 60.4 | 59.7 | 64.6 | 63.3 |
| T&T | 47.9 | 30.9 | 31.6 | 29.6 | 31.2 | 33.6 | 40.3 |
| Galleria | 23.2 | 19.8 | 19.5 | 19.1 | 18.6 | 19.8 | 20.5 |
| Mean | 50.19 | 34.06 | 33.39 | 32.53 | 33.60 | 36.58 | 36.61 |

WPF22 (λ p^2 from 1 to 10^5, first 10 products of each supermarket) is level with WPF11 at all 12. Means WPF11 / WPF22 are 44.2 / 44.5, 40.2 / 39.6 and 30.7 / 30.7.

Four versions of WPF11 with a penalty λ_t for every price change. Means over the 12 supermarkets.

| Version | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Constant λ | 45.3 | 40.4 | 32.5 |
| All fitted at once, λ_t = λ / (1 + λ S_t) with S_t the size of the shift | 45.3 | 40.5 | 32.8 |
| The same, frozen after 13 weeks | 45.3 | 40.5 | 32.8 |
| λ / 10 when the new price was never seen before | 45.3 | 40.2 | 32.7 |
| Tuned λ, frozen after 13 weeks | 45.6 | 40.5 | 32.5 |

With the best parameter in hindsight the first three gain at most 0.2 over a constant λ. Scripts refine-functions.jl, refine-check.jl, refine-check-W2.jl, refine-run.jl and refine-score.jl in
temp/bidding, output in temp/bidding/out/refine-score.txt.

### Why a varying λ_t does not help, 10 Woolworths products

The products have 34 to 61 price changes each (picked for speed on that alone). Scores with equal weights at 100, best λ in hindsight in brackets.

| λ_t | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Constant | 71.6 (62.5) | 63.4 (56.6) | 52.3 (49.9) |
| Each multiplier chosen in hindsight | (55.9) | (47.9) | (43.0) |
| λ over the weeks the new price has lasted | 73.3 (65.5) | 66.5 (58.0) | 53.3 (49.7) |
| The same relative to the average earlier run | 71.7 (63.6) | 63.5 (55.6) | 53.5 (50.3) |
| λ / 10 once the new price has lasted 4 weeks | 72.6 (63.7) | 63.3 (55.7) | 51.5 (49.6) |
| The same for price rises only | 72.6 (63.7) | 64.4 (56.6) | 52.4 (49.9) |
| Recent λ_t fitted to the energy score since the change, frozen after 13 weeks | 72.5 (63.2) | 64.8 (55.6) | 54.0 (49.2) |
| The same fitted to profit | 73.1 (65.2) | 64.4 (57.3) | 57.1 (50.5) |

The hindsight gain of 7 to 9 points comes from 97 of 1,464 multipliers. No rule or fit that uses only past weeks finds it, and
part of it is luck because it is picked after the fact. The new-price rule changes the price charged in 39, 20 and 49 of 800 weeks and is better in 14, 9 and 23 of them and worse in 23, 11 and 21.
The chance of a low price next week (below the usual price) is 20% after a usual week and 24%, 46%, 74% and 88% after 1, 2, 3 and 4 or more low weeks in a row, so a lasting change only shows after
about three weeks. Similar weeks scores 71.8, 64.8 and 55.2 on these products, level with WPF11. Scripts lambda-diagnosis.jl, lambda-rules.jl, lambda-fitted.jl and lambda-order.jl
in temp/bidding, output in temp/bidding/out/lambda-*.txt.

### Past λ_t frozen and one tuned λ for the last x weeks, 20 Woolworths products

Each week every value of the recent λ is solved once with the older λ_t frozen, and its profit is recorded. The value with the most recorded profit over the last x weeks is used. The oldest recent week is
then frozen at that value and the next week joins. The work per week is that of a constant λ. An x longer than the data gives the constant λ exactly. The earlier version frozen after 13 weeks judged λ on
all past weeks, so it stayed close to a constant λ. Equal weights are 100.

| Method | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Windowing | 66.4 | 62.0 | 53.1 |
| Smoothing | 69.9 | 65.8 | 53.6 |
| Constant λ | 69.6 | 61.7 | 48.7 |
| Frozen, x = 8 | 68.6 | 59.9 | 48.0 |
| Frozen, x = 13 | 69.9 | 60.3 | 49.4 |
| Frozen, x = 26 | 70.6 | 62.9 | 50.9 |
| Frozen, x = 52 | 68.2 | 61.5 | 49.6 |
| Frozen, x tuned per product from 8, 13, 26, 52 and all weeks | 68.0 | 59.9 | 47.6 |
| Constant λ tuned on the last x weeks, x tuned in the same way | 68.8 | 61.4 | 48.0 |

The version with tuned x is not clearly ahead of the constant λ (t over weeks and products -0.8/-0.6, -1.4/-1.6 and -1.4/-0.8). On the first 10 products it scores 73.3, 62.0 and 50.9 against 71.6, 63.4 and
52.3, and on the other 10 it scores 64.3, 58.4 and 45.9 against 68.1, 60.6 and 46.9. The 20 products have 9 to 76 price changes, and the 10 slowest Woolworths products are left out. Scripts
lambda-recorded.jl, lambda-recorded-all.jl and lambda-evidence.jl in temp/bidding.

### Past λ_t frozen at 14 supermarkets, 30 products each

x = 13 was chosen as the main version and x = 8 as the check before this run. Billa, Spar, Jasons and ParknShop are left out for time. Equal weights are 100.

| Supermarket | 0.3 constant | 0.3 x = 13 | 0.3 x = 8 | 0.5 constant | 0.5 x = 13 | 0.5 x = 8 | 0.7 constant | 0.7 x = 13 | 0.7 x = 8 |
|---|---|---|---|---|---|---|---|---|---|
| Woolworths | 73.7 | 75.6 | 76.3 | 65.3 | 63.9 | 65.0 | 47.5 | 48.4 | 47.7 |
| Coles | 66.9 | 69.1 | 69.0 | 52.7 | 52.7 | 55.7 | 48.8 | 49.7 | 50.8 |
| Hofer | 15.5 | 15.7 | 15.7 | 13.3 | 13.5 | 13.5 | 11.0 | 12.1 | 13.0 |
| Spar Slovenia | 15.7 | 17.8 | 17.7 | 11.7 | 13.6 | 13.6 | 7.4 | 8.6 | 8.7 |
| Metro | 60.4 | 63.0 | 60.4 | 50.2 | 54.6 | 52.6 | 39.8 | 45.5 | 44.6 |
| Loblaws | 45.7 | 46.3 | 45.4 | 39.6 | 39.4 | 39.4 | 27.3 | 28.8 | 29.3 |
| No Frills | 51.2 | 52.0 | 50.7 | 47.1 | 47.8 | 46.9 | 40.7 | 44.7 | 42.7 |
| Voila | 49.7 | 51.1 | 50.9 | 43.2 | 45.1 | 46.6 | 38.0 | 42.9 | 43.9 |
| Walmart | 24.6 | 26.4 | 28.4 | 23.4 | 24.9 | 26.0 | 20.6 | 22.2 | 24.0 |
| Save-On-Foods | 73.2 | 79.6 | 79.0 | 70.9 | 74.7 | 74.3 | 60.4 | 61.5 | 62.1 |
| T&T | 41.4 | 48.6 | 50.5 | 43.6 | 46.3 | 47.7 | 29.6 | 37.0 | 45.4 |
| Galleria | 25.5 | 28.2 | 28.4 | 23.2 | 26.5 | 27.3 | 19.1 | 21.8 | 21.9 |
| Aeon | 28.4 | 30.2 | 30.1 | 23.3 | 25.4 | 26.0 | 18.9 | 21.6 | 21.7 |
| Watsons | 33.7 | 34.3 | 35.7 | 32.0 | 33.6 | 34.3 | 26.8 | 28.1 | 29.5 |
| Mean | 43.3 | 45.6 | 45.6 | 38.5 | 40.2 | 40.7 | 31.1 | 33.8 | 34.7 |

x = 13 scores lower than the constant λ in 2 of 42 cases and higher in 39. It is clearly behind in 11 and never clearly ahead. x = 8 is clearly behind in 15 and never clearly ahead. Windowing averages 43.8,
39.6 and 32.5 and smoothing 43.5, 40.0 and 31.9. The loss comes from judging λ on few weeks. A constant λ tuned on the last 13 weeks averages 45.3, 40.0 and 33.6, so freezing changes it by 0.2 to 0.3.
Freezing with λ judged on all past weeks changed nothing either (see the 12 quick supermarkets above). Longer tuning removes the loss (next section). 3 of about 4.6 million solves failed and used equal weights.
Scripts lambda-fixed.jl, lambda-fixed-score.jl and lambda-fixed-why.jl in temp/bidding.

### Past λ_t frozen with longer tuning, 18 supermarkets, 30 products each

Each product's λ is the constant λ with the most profit so far, as in the current best. The last 13 weeks use the λ that is best now. A week leaving them keeps its λ for good. Freezing starts with the first
test week. This needs one solve a week on top of the constant λ and took about 4 minutes for all 18 supermarkets. Means over the supermarkets, with equal weights at 100.

| Method | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Windowing | 41.9 | 37.9 | 31.5 |
| Smoothing | 41.7 | 38.3 | 31.0 |
| Constant λ | 41.6 | 37.3 | 30.4 |
| Frozen after 13 weeks, tuned on all past weeks | 41.7 | 37.3 | 30.4 |
| Frozen after 13 weeks, tuned on the last 52 weeks | 41.6 | 37.4 | 30.5 |
| Frozen at once, tuned on all past weeks | 42.3 | 37.9 | 30.9 |
| Frozen at once, tuned on the last 52 weeks | 42.2 | 38.2 | 31.1 |

Frozen after 13 weeks with all past weeks is level with the constant λ in all 54 cases. Against smoothing it is ahead, level and behind in 1/17/0, 2/15/1 and 4/14/0, and against windowing in 1/16/1, 3/14/1 and
5/13/0. Its frozen λ_t change during the test for about 65% of products, with the largest typically 2 times the smallest. With 52 weeks they change for 86% and by 9 to 11 times, but the clear wins over smoothing
fall to 0, 3 and 2. With a constant λ, tuning on the last 52 weeks matches all past weeks, 13 and 26 weeks are clearly worse, and tuning on all products together is worse. Solving every recent λ with the past
frozen gives 40.7, 36.9 and 29.3 for x = 13 with all past weeks on the 10 fastest supermarkets, against 40.3, 36.6 and 29.4 for the constant λ. Scripts lambda-tuning-length.jl, lambda-long.jl, lambda-once.jl,
lambda-long-score.jl and lambda-once-compare.jl in temp/bidding.

### A third of λ at price rises beats the constant λ at ten supermarkets

λ_t is λ at a price cut and λ/3 at a price rise, fixed when the change happens. λ is tuned per product on all past weeks, so there is still one tuned parameter. The rule was the best of nine screened on the first
30 products of the ten fastest supermarkets. The others were cuts 3 or 10 times larger, new yearly highs 10 or 100 times smaller, λ_t proportional to the size of the change or its inverse, weeks in which many
products change, and small rises. It was then tested unchanged on products 31 to 100 of the same ten supermarkets and on the first 30 products of the other eight. Equal weights are 100.

| Products | Cost | Windowing | Smoothing | Constant λ | Rule | Rule, also frozen after 13 weeks |
|---|---|---|---|---|---|---|
| Used to choose the rule (10 supermarkets) | 0.3 | 41.0 | 40.3 | 40.3 | 39.6 | 39.7 |
| | 0.5 | 37.8 | 37.9 | 36.6 | 36.3 | 36.6 |
| | 0.7 | 30.7 | 29.8 | 29.4 | 29.1 | 29.1 |
| 700 new products (same 10) | 0.3 | 37.7 | 37.6 | 37.2 | 36.5 | 36.6 |
| | 0.5 | 33.3 | 33.3 | 32.7 | 32.4 | 32.4 |
| | 0.7 | 28.4 | 27.8 | 27.3 | 26.9 | 26.9 |
| 8 other supermarkets | 0.3 | 43.0 | 43.4 | 43.3 | 43.5 | 43.5 |
| | 0.5 | 38.0 | 38.8 | 38.1 | 38.1 | 38.1 |
| | 0.7 | 32.6 | 32.4 | 31.7 | 31.6 | 31.6 |

On the new products the gap is -0.70, -0.30 and -0.43 (t over supermarkets -2.7, -1.5 and -2.8), with 185, 169 and 159 products better and 62, 65 and 68 worse. At the other eight supermarkets the rule is level on
average, with 82, 85 and 90 products better and 59, 62 and 51 worse, and it loses at Jasons (cost 0.3) and ParknShop. Over both tests it is clearly ahead of the constant λ at 2, 3 and 5 of 18 and never clearly
behind. Against smoothing it is ahead, level and behind in 3/13/2, 5/12/1 and 5/12/1, where the constant λ has 2/16/0, 3/14/1 and 3/15/0. Factors of 2 and 10 give gaps of -0.79, -0.06, -0.11 and -0.78, +0.08,
-0.37 on the first group, against -0.66, -0.29 and -0.32 for 3. Eight of the ten fast supermarkets are Canadian and cover the same months. Tuning λ on the profit of all three costs together is worse at costs 0.3
and 0.7, and fading past weeks with a half-life of a year gains at most 0.1. Scripts lambda-signal.jl, lambda-state.jl, lambda-state-score.jl, lambda-fresh.jl (reproduces the saved profits exactly),
lambda-fresh-score.jl, lambda-rise-all.jl and lambda-rise-frozen.jl in temp/bidding.

### General settings for λ_t, none beats the constant λ everywhere

The rule for price rises above is too specific to shops, so only settings that mean the same for any data are considered here. The best one gives the last 26 weeks 0.3 λ and older weeks λ, and lets past profit fade
with a half-life of 52 weeks when λ is tuned. Equal weights are 100.

| Products | Cost | Windowing | Smoothing | Constant λ | Constant λ, fading | Last 26 weeks smaller, fading |
|---|---|---|---|---|---|---|
| Used to choose (10 supermarkets) | 0.3 | 41.0 | 40.3 | 40.3 | 40.3 | 40.0 |
| | 0.5 | 37.8 | 37.9 | 36.6 | 36.4 | 36.2 |
| | 0.7 | 30.7 | 29.8 | 29.4 | 29.3 | 29.2 |
| 700 other products (same 10) | 0.3 | 37.7 | 37.6 | 37.2 | 37.0 | 37.0 |
| | 0.5 | 33.3 | 33.3 | 32.7 | 32.6 | 32.5 |
| | 0.7 | 28.4 | 27.8 | 27.3 | 27.3 | 27.1 |
| 8 other supermarkets (clean test) | 0.3 | 43.0 | 43.4 | 43.3 | 43.1 | 43.4 |
| | 0.5 | 38.0 | 38.8 | 38.1 | 38.2 | 37.9 |
| | 0.7 | 32.6 | 32.4 | 31.7 | 31.7 | 31.8 |

The combination was noticed after its scores on the 700 products were known, so only the eight supermarkets are a clean test, with gaps of +0.10, -0.20 and +0.05. On the first group a smaller λ_t for the last 4, 13 or
26 weeks helps in 8 of 9 cases, by up to 0.45, and a larger one does not. For x = 13, fixed before the tests, the gaps are -0.01, -0.17 and 0.00 on the 700 products and +0.40, -0.18 and +0.06 at the eight supermarkets.
Multipliers that grow or shrink smoothly with age, and choosing the number of tuning weeks or the half-life from past profit for each product or supermarket, give nothing steady. Scripts lambda-choose-x.jl,
lambda-state.jl, lambda-general-all.jl, lambda-general-fade.jl and lambda-general-final.jl in temp/bidding, output in temp/bidding/out/lambda-general-*.txt and lambda-choose-x.txt.

### Past λ_t frozen and x tuned per product, 14 supermarkets

This is the version that scored 68.0, 59.9 and 47.6 against 69.6, 61.7 and 48.7 for the constant λ on 20 Woolworths products. Each product chooses x from 8, 13, 26, 52 and all weeks by past profit. It is run here
unchanged on 30 products of 14 supermarkets and repeats those 20 products exactly. Equal weights are 100.

| Method | Cost 0.3 | Cost 0.5 | Cost 0.7 |
|---|---|---|---|
| Windowing | 43.8 | 39.6 | 32.5 |
| Smoothing | 43.5 | 40.0 | 31.9 |
| Constant λ | 43.3 | 38.5 | 31.1 |
| x = 8 | 45.6 | 40.7 | 34.7 |
| x = 13 | 45.6 | 40.2 | 33.8 |
| x = 26 | 44.8 | 39.7 | 32.4 |
| x = 52 | 43.4 | 38.6 | 31.2 |
| x tuned per product | 43.8 | 38.8 | 32.0 |

With x tuned the gaps to the constant λ are +0.53, +0.23 and +0.88, with 85, 79 and 59 products better and 145, 127 and 144 worse. It is clearly behind in 3 of 42 cases and never clearly ahead. At Woolworths with all 30
products the gaps are +0.1, -1.3 and -0.7. Ties going to the largest x give +0.19, -0.13 and +0.49. Scripts lambda-fixed-long.jl and lambda-tuned-x.jl in temp/bidding, output in temp/bidding/out/lambda-tuned-x.txt.

### DLBA at Woolworths

DLBA chooses the price with the highest worst-case expected profit over a type-1 Wasserstein ball of radius ε around the weighted past prices.
Only a lower rival price hurts the seller, so the worst case moves past prices at or above x to just below x, closest first. For
each pair of past price levels the worst-case profit is (ξ_b - c - u)(M - E/u) with u = ξ_b - x, where M is the weight at or above x and E is ε plus the
cost of moving the levels between x and ξ_b up to ξ_b. The best u is the square root of (ξ_b - c)E/M, cut off at the ends of the interval.
The best pair gives the exact price. The weights are proportional to 1 - (ρ/ε) age, cut off at zero. The solver agrees with a linear program
to 1e-7 and the weights with source/weights.jl to 3e-5.

The same 100 products, 80 test weeks and tuning as above. DLBA has 26 values of ρ/ε (1, 0 and 24 values from 0.001 to 0.75) and 12 radii
(0 and 0.001 to 100 dollars, two values a factor of 10). W1-DRO with equal weights tunes the radius only.

| Cost | Windowing | Smoothing | W1-DRO, equal weights | DLBA | WPF11 | t of WPF11 against DLBA (weeks / products) | t of WPF11 against W1-DRO, equal weights |
|---|---|---|---|---|---|---|---|
| 0.3 | 76.8 | 77.9 | 100.4 | 77.8 | 76.0 | -2.5 / -2.2 | -13.5 / -6.3 |
| 0.5 | 66.1 | 68.4 | 98.3 | 67.0 | 64.0 | -3.0 / -3.9 | -13.5 / -6.9 |
| 0.7 | 48.3 | 49.1 | 99.6 | 49.2 | 45.5 | -4.9 / -4.0 | -19.8 / -6.7 |

A finer grid (51 values of ρ/ε and 66 radii from a millionth of a dollar) gives DLBA 77.8, 67.0 and 49.4. Tuning almost always picks radius 0, so
DLBA reduces to its weights. With equal weights any fixed radius above 0 is worse than radius 0 (105.8 at 0.001 and 148.0 at 0.1 dollars, cost
0.5). Scripts dro-pricing.jl, dro-pricing-check.jl, dlba-compare.jl and dro-woolworths.jl in temp/bidding, output in temp/bidding/out/dlba.txt
and dro-woolworths.txt.

### All 18 supermarkets with the old rule for ties, superseded

The same settings at 16 more supermarkets, with 100 random products each (all 56 at Aeon, and 30 at Spar and Billa to save time). In Hong
Kong λ starts at 0.01, fixed before the run, because a Hong Kong dollar is worth much less. Scores are totals as above.

**Cost 0.3**

| Supermarket | Products | Test weeks | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing |
|---|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 108.6 | 76.8 | 77.9 | 76.2 | -2.0 / -2.0 | -0.7 / -0.6 |
| Coles | 100 | 80 | 103.4 | 68.8 | 69.8 | 66.8 | -3.6 / -2.6 | -2.2 / -2.1 |
| Billa | 30 | 249 | 14.9 | 14.6 | 15.1 | 14.5 | -2.0 / -1.1 | -0.4 / -0.4 |
| Spar | 30 | 218 | 15.6 | 15.4 | 15.8 | 15.5 | -0.9 / -0.7 | 0.1 / 0.1 |
| Hofer | 100 | 62 | 15.1 | 17.7 | 17.0 | 18.0 | 2.3 / 2.5 | 1.2 / 1.1 |
| Spar Slovenia | 100 | 61 | 18.1 | 18.2 | 18.1 | 19.8 | 1.6 / 1.2 | 1.5 / 1.1 |
| Aeon, Hong Kong | 56 | 163 | 28.6 | 27.6 | 27.7 | 28.9 | 2.5 / 2.5 | 3.0 / 2.6 |
| Watsons, Hong Kong | 100 | 162 | 41.3 | 38.2 | 37.7 | 39.2 | 3.4 / 1.7 | 2.2 / 1.7 |
| Jasons, Hong Kong | 100 | 163 | 77.6 | 59.1 | 58.5 | 60.0 | 2.2 / 2.4 | 1.4 / 1.3 |
| ParknShop, Hong Kong | 100 | 162 | 67.7 | 50.6 | 50.2 | 54.1 | 4.4 / 3.6 | 4.0 / 4.1 |
| Metro, Canada | 100 | 64 | 57.4 | 57.1 | 55.6 | 57.5 | 2.4 / 2.3 | 0.8 / 0.5 |
| Loblaws, Canada | 100 | 64 | 49.1 | 46.5 | 46.1 | 45.5 | -1.0 / -0.6 | -1.5 / -1.0 |
| No Frills, Canada | 100 | 64 | 47.3 | 44.7 | 45.6 | 46.6 | 1.1 / 0.8 | 2.2 / 2.4 |
| Voila, Canada | 100 | 64 | 47.7 | 45.1 | 45.4 | 44.8 | -0.8 / -0.6 | -0.4 / -0.4 |
| Walmart, Canada | 100 | 64 | 22.1 | 23.5 | 23.1 | 24.5 | 4.6 / 3.7 | 4.0 / 2.7 |
| Save-On-Foods, Canada | 100 | 56 | 75.3 | 69.5 | 68.6 | 69.6 | 1.2 / 1.2 | 0.1 / 0.1 |
| T&T, Canada | 100 | 64 | 42.7 | 42.9 | 43.0 | 44.0 | 1.8 / 1.2 | 2.3 / 1.7 |
| Galleria, Canada | 100 | 64 | 21.1 | 22.9 | 22.1 | 22.9 | 2.4 / 1.4 | -0.0 / -0.0 |

**Cost 0.5**

| Supermarket | Products | Test weeks | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing |
|---|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 111.2 | 66.3 | 68.8 | 64.0 | -4.4 / -3.7 | -2.4 / -2.4 |
| Coles | 100 | 80 | 106.3 | 59.3 | 59.9 | 56.1 | -6.5 / -2.5 | -6.2 / -2.1 |
| Billa | 30 | 249 | 12.8 | 11.9 | 12.2 | 11.2 | -4.6 / -2.5 | -3.5 / -2.6 |
| Spar | 30 | 218 | 13.6 | 12.5 | 12.8 | 12.4 | -1.0 / -0.8 | -0.4 / -0.3 |
| Hofer | 100 | 62 | 12.8 | 15.0 | 14.3 | 15.2 | 2.3 / 2.8 | 0.7 / 0.6 |
| Spar Slovenia | 100 | 61 | 16.2 | 13.9 | 13.5 | 15.5 | 1.6 / 1.1 | 1.6 / 1.2 |
| Aeon, Hong Kong | 56 | 163 | 23.2 | 23.2 | 23.3 | 24.1 | 1.8 / 1.7 | 2.3 / 1.7 |
| Watsons, Hong Kong | 100 | 162 | 36.3 | 35.4 | 34.9 | 36.2 | 2.9 / 1.8 | 1.6 / 1.7 |
| Jasons, Hong Kong | 100 | 163 | 68.8 | 57.1 | 56.8 | 58.1 | 2.5 / 2.2 | 1.6 / 1.8 |
| ParknShop, Hong Kong | 100 | 162 | 59.0 | 48.7 | 48.0 | 52.1 | 4.5 / 3.6 | 4.6 / 3.9 |
| Metro, Canada | 100 | 64 | 50.9 | 49.4 | 48.5 | 48.9 | 0.5 / 0.5 | -0.6 / -0.5 |
| Loblaws, Canada | 100 | 64 | 45.4 | 40.1 | 41.5 | 39.2 | -4.0 / -1.3 | -1.4 / -1.0 |
| No Frills, Canada | 100 | 64 | 44.0 | 41.2 | 41.4 | 42.4 | 1.5 / 1.2 | 1.2 / 1.6 |
| Voila, Canada | 100 | 64 | 42.9 | 38.9 | 38.5 | 36.6 | -2.6 / -1.7 | -3.0 / -1.8 |
| Walmart, Canada | 100 | 64 | 19.2 | 20.9 | 20.3 | 22.0 | 4.7 / 4.5 | 2.7 / 2.8 |
| Save-On-Foods, Canada | 100 | 56 | 70.8 | 66.1 | 65.2 | 64.2 | -1.4 / -1.1 | -2.2 / -1.9 |
| T&T, Canada | 100 | 64 | 42.4 | 41.3 | 41.3 | 43.7 | 2.6 / 2.0 | 3.5 / 2.2 |
| Galleria, Canada | 100 | 64 | 20.7 | 21.2 | 20.8 | 21.8 | 2.4 / 1.5 | 1.1 / 1.2 |

**Cost 0.7**

| Supermarket | Products | Test weeks | Last week | Windowing | Smoothing | WPF11 | t against smoothing | t against windowing |
|---|---|---|---|---|---|---|---|---|
| Woolworths | 100 | 80 | 115.5 | 48.4 | 49.2 | 45.9 | -3.5 / -3.4 | -3.9 / -3.6 |
| Coles | 100 | 80 | 116.1 | 46.6 | 47.3 | 45.1 | -4.3 / -2.1 | -2.9 / -2.2 |
| Billa | 30 | 249 | 10.6 | 8.1 | 8.2 | 7.3 | -4.4 / -4.0 | -3.9 / -3.9 |
| Spar | 30 | 218 | 11.2 | 8.9 | 8.4 | 8.6 | 0.8 / 0.5 | -1.2 / -0.9 |
| Hofer | 100 | 62 | 10.8 | 12.4 | 11.8 | 12.8 | 3.5 / 3.2 | 1.1 / 1.1 |
| Spar Slovenia | 100 | 61 | 13.5 | 10.2 | 9.4 | 11.3 | 2.0 / 1.4 | 1.4 / 1.3 |
| Aeon, Hong Kong | 56 | 163 | 20.8 | 20.1 | 19.9 | 19.8 | -0.2 / -0.2 | -0.9 / -0.7 |
| Watsons, Hong Kong | 100 | 162 | 32.6 | 32.3 | 31.7 | 31.5 | -0.4 / -0.5 | -1.6 / -1.3 |
| Jasons, Hong Kong | 100 | 163 | 61.2 | 52.3 | 51.0 | 51.9 | 1.5 / 1.2 | -0.8 / -0.8 |
| ParknShop, Hong Kong | 100 | 162 | 50.1 | 44.6 | 43.8 | 46.2 | 4.1 / 3.9 | 2.6 / 2.6 |
| Metro, Canada | 100 | 64 | 43.0 | 38.8 | 37.5 | 37.7 | 0.4 / 0.4 | -1.9 / -2.6 |
| Loblaws, Canada | 100 | 64 | 43.9 | 33.4 | 35.5 | 33.3 | -3.3 / -1.4 | -0.2 / -0.2 |
| No Frills, Canada | 100 | 64 | 40.9 | 37.4 | 35.8 | 36.3 | 0.7 / 0.4 | -1.5 / -0.8 |
| Voila, Canada | 100 | 64 | 40.8 | 32.4 | 31.4 | 30.0 | -1.4 / -1.3 | -3.1 / -2.2 |
| Walmart, Canada | 100 | 64 | 17.4 | 19.1 | 17.7 | 19.1 | 3.7 / 2.9 | 0.1 / 0.1 |
| Save-On-Foods, Canada | 100 | 56 | 70.4 | 55.4 | 55.3 | 56.4 | 1.2 / 1.1 | 1.5 / 1.2 |
| T&T, Canada | 100 | 64 | 44.7 | 31.5 | 31.5 | 31.1 | -0.5 / -0.6 | -0.4 / -0.6 |
| Galleria, Canada | 100 | 64 | 21.4 | 19.6 | 19.1 | 20.1 | 1.4 / 1.8 | 0.9 / 1.0 |

WPF11 counts as ahead of or behind smoothing when both t statistics are 2 or more in size. It is ahead, level and behind at 2, 10 and 6 supermarkets at cost 0.3, 3, 10 and 5 supermarkets at cost 0.5, 3, 12 and 3 supermarkets at cost 0.7.
Scripts hundred-more.jl, thirty-more.jl and hundred-more-score.jl in temp/bidding, output in temp/bidding/out/hundred-all.txt.

## Superseded, one problem per supermarket (17 December 2026)

One observation is one week, and it holds the price of every product in plain currency. Each supermarket (or product
category) has one WPF problem, one λ and one set of weights. WPF11 uses the L1 norm and WPF22 the squared Euclidean norm.
Products are those on sale from the start to the end of the records. The first 25% of weeks only collect prices, the
next 25% are used only for tuning and the last 50% are scored. Each week the seller sets a price for every product, sees the
rival's prices, adds them to the data and moves on. Each method uses the single parameter with the most profit in all earlier
weeks since tuning started, out of about 12 values that end at equal weights. Scores are profit lost against a seller who
knows next week's prices, with equal weights on every earlier week = 100. Lower is better.

**Main test.** WPF22 was picked after looking at Coles and Woolworths, so it was tested on the product categories of six
supermarkets that had not been run in this way (Billa, Spar, ParknShop, Jasons, Watsons and Aeon). The test was fixed before
the run. WPF22 loses to smoothing at every cost and is level with windowing. It beats WPF11.

| Cost | Categories | Last week | Windowing | Smoothing | WPF11 | WPF22 | WPF22 minus smoothing (t) | WPF22 minus windowing (t) |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 79 | 52.2 | 41.5 | 40.5 | 43.0 | 41.8 | +1.26 (4.2) | +0.25 (1.0) |
| 0.5 | 79 | 45.6 | 38.7 | 37.8 | 39.7 | 38.9 | +1.05 (2.9) | +0.15 (0.6) |
| 0.7 | 79 | 40.6 | 34.6 | 33.7 | 35.6 | 34.6 | +0.92 (3.1) | -0.06 (-0.3) |

**By supermarket, categories (brands in Canada), cost 0.5.**

| Supermarket | Groups | Windowing | Smoothing | WPF11 | WPF22 | WPF22 minus smoothing (t) | WPF22 minus windowing (t) |
|---|---|---|---|---|---|---|---|
| Coles | 11 | 61.4 | 63.1 | 62.4 | 60.7 | -2.39 (-2.4) | -0.64 (-1.2) |
| Woolworths | 15 | 68.0 | 67.8 | 69.0 | 67.3 | -0.51 (-0.7) | -0.73 (-0.7) |
| Billa | 12 of 49 | 20.9 | 21.3 | 20.1 | 19.8 | -1.53 (-2.6) | -1.11 (-1.8) |
| Loblaws, Canada | 23 | 45.4 | 45.0 | 43.4 | 43.7 | -1.29 (-1.8) | -1.75 (-1.7) |
| Metro, Canada | 24 | 51.9 | 52.1 | 52.6 | 51.6 | -0.56 (-1.0) | -0.36 (-0.4) |
| Spar | 12 | 12.2 | 11.8 | 12.0 | 11.9 | +0.02 (0.3) | -0.36 (-1.0) |
| Aeon, Hong Kong | 2 | 16.3 | 16.4 | 16.3 | 16.3 | -0.18 | 0.00 |
| Watsons, Hong Kong | 6 | 32.2 | 32.1 | 32.5 | 32.7 | +0.67 (1.1) | +0.58 (1.1) |
| Jasons, Hong Kong | 22 | 54.0 | 52.9 | 55.4 | 53.9 | +1.03 (1.6) | -0.06 (-0.1) |
| No Frills, Canada | 23 | 48.2 | 46.9 | 47.9 | 48.4 | +1.52 (1.7) | +0.26 (0.4) |
| ParknShop, Hong Kong | 25 | 49.9 | 48.0 | 52.3 | 51.0 | +2.98 (3.8) | +1.09 (1.8) |

The t statistics treat categories as independent although they share the same weeks, so they are too large.

- **Every test in plain currency.** Over 2,016 tests (672 product sets at three costs, 18 supermarkets) WPF22 has a lower
  loss than smoothing in 573 and a higher one in 1,104. Against windowing the counts are 675 and 976.
- **Tuning is not the reason.** With the best parameter in hindsight the main test at cost 0.5 gives windowing 37.6,
  smoothing 37.0, WPF11 38.6 and WPF22 37.7. Tuning on the last 52, 26 or 13 weeks and both halves of the test period give
  the same ranking of WPF22 and smoothing.
- **Normalising prices changes almost nothing.** On the same 164 categories WPF22 scores 48.1 in plain currency and 47.9 with
  each product divided by its early median price (t 0.8, cost 0.5).
- **Billa** was one of six supermarkets in the main test and was singled out after the results. Only 12 of its 49 categories
  were run. The other 37 have not been looked at.

Scripts joint-night.jl, night-score.jl and night-extra.jl in temp/bidding, tables in temp/bidding/out/night-table.txt and
night-extra.txt, runs in temp/bidding/out/night. The run stopped at 9:30 with 149 of 1,494 runs not started (normalised Billa
categories and random subsets at the six supermarkets of the main test). Another 12 were skipped because no price moved in the first 25%.

## Superseded, separate problem for each product with log prices (17 December 2026)

Each week the seller sets one price for one product, sees the rival's price, scores that week, adds
it to the data and moves on. Every earlier price is weighted. The first weeks only collect prices
(108 weeks for Billa, Spar and Hong Kong, 56 for Australia, 30 for the rest). The next 26 weeks
are used only for tuning. After that costs count, and each week uses the single parameter that has done
best for the chain in all earlier weeks. Products are random samples. Scores are profit lost against a seller who
knows next week's price, with equal weights on every earlier price = 100, at cost 0.5. Last is
last week's price. The t statistics compare WPF11 with smoothing, over products / over weeks, and
"ahead" or "behind" needs both to be 2 or more in size.

| Chain | Products | Scored weeks | Last | Window | Smoothing | WPF11 | WPF22 | t | WPF11 is |
|---|---|---|---|---|---|---|---|---|---|
| Coles | 60 | 75 to 83 | 116.2 | 72.8 | 75.6 | 67.7 | 69.1 | -4.8/-12.1 | ahead |
| Woolworths | 59 | 74 to 83 | 121.5 | 70.3 | 69.6 | 63.3 | 63.6 | -5.3/-5.7 | ahead |
| Metro, Canada | 60 | 86 to 90 | 53.5 | 53.3 | 52.1 | 49.4 | 49.5 | -2.1/-6.3 | ahead |
| Billa | 100 | 361 to 372 | 35.0 | 35.0 | 34.4 | 33.9 | not run | -1.6/-2.0 | level |
| Loblaws, Canada | 60 | 75 | 44.2 | 44.2 | 44.1 | 43.3 | 44.5 | -1.5/-2.1 | level |
| Voila, Canada | 60 | 75 | 46.2 | 46.2 | 45.0 | 43.1 | 43.0 | -1.6/-2.3 | level |
| Hofer | 60 | 73 | 17.2 | 17.2 | 17.4 | 17.2 | 17.2 | -5.4/-1.5 | level |
| No Frills, Canada | 60 | 75 | 50.3 | 50.3 | 50.2 | 50.3 | 50.6 | 0.4/0.5 | level |
| Save-On-Foods, Canada | 60 | 60 | 81.6 | 81.6 | 80.8 | 81.2 | 80.7 | 0.5/0.8 | level |
| Aeon, Hong Kong | 39 | 193 | 28.3 | 28.3 | 28.3 | 28.3 | not run | 0.8/0.8 | level |
| T&T, Canada | 59 | 85 to 90 | 43.0 | 43.0 | 43.0 | 43.0 | 43.3 | 1.4/1.1 | level |
| Spar Slovenia | 58 | 70 | 46.9 | 34.3 | 33.9 | 34.3 | 36.5 | 0.3/0.7 | level |
| Walmart, Canada | 60 | 85 to 89 | 26.3 | 26.3 | 26.1 | 26.5 | 26.8 | 2.0/2.4 | behind |
| Spar | 100 | 307 | 25.0 | 25.0 | 24.4 | 24.8 | not run | 2.4/3.6 | behind |
| Watsons, Hong Kong | 100 | 193 | 41.7 | 41.7 | 41.3 | 41.7 | not run | 2.2/2.7 | behind |
| Jasons, Hong Kong | 100 | 193 | 69.4 | 61.2 | 58.3 | 61.6 | not run | 4.1/5.9 | behind |
| Galleria, Canada | 59 | 85 to 90 | 46.9 | 46.9 | 44.8 | 46.6 | 46.1 | 3.4/3.8 | behind |
| ParknShop, Hong Kong | 100 | 193 | 56.2 | 46.6 | 45.1 | 49.9 | not run | 6.2/9.4 | behind |

WPF11 is ahead at 3 chains, behind at 6 and level at 9. Dominick's (Chicago, 1989 to 1997) was also run and came
out level at cost 0.5. It is left out because the data are too old, not because of its result. At cost 0.3 it is ahead at Coles and Woolworths only,
and at cost 0.7 at Coles and Billa only. The wide lead at Billa below (22.5 against 18.0) came from
holding the price for 13 weeks. At most chains prices stay put from week to week, so last week's
price is hard to beat. At Coles and Woolworths it is worse than equal weights.

Scripts weekly-roll.jl, weekly-roll-all.jl (exact faster WPF11, checked by check-counted.jl) and
weekly-score.jl in temp/bidding, with every cost in temp/bidding/out/weekly-table.txt.

# Superseded results with prices held 13 or 4 weeks

## Problem

A seller with unit cost c sets one price x for the next 13 weeks. In each of those weeks the
seller makes the sale only if x is at or below the rival's shelf price ξ of that week, for a
profit of (x − c)·1{x ≤ ξ}. A new price is set every 4 weeks. The scenarios are the rival's last
104 weekly prices and each method supplies their weights. The best price for a weighted set of
scenarios is found by trying every scenario price.

The costs are 0, 0.3, 0.5, 0.6, 0.7, 0.8 and 0.9 of the median of the product's first 104 prices.
The clairvoyant charges the best single price for the 13 weeks that follow.

## Methods and tuning

| Method | Weights on the last 104 prices | Parameters |
|---|---|---|
| SAA all | equal weights on every earlier price (the benchmark, score 100) | none |
| SAA 2y | equal weights | none |
| Windowing | equal weights on the last k prices | 10 window sizes from 2 weeks |
| Smoothing | weights falling by a constant factor per week | 10 effective sizes from 1.5 |
| WPF11 | W1 penalty, distance between log prices | 10 values of λ from 0.03 to 300 |
| WPF22 | W2² penalty, squared distance between log prices | 10 values of λ from 0.03 to 3000 |
| Rule | charge the regular price (highest price of the last 4 weeks) | none |

Every grid ends at equal weights. One parameter per method is used for all products of a chain.
It is the single best parameter on the past decisions whose 13 weeks are over, with ties going to
the choice nearest SAA. The first 25 decisions are not scored, so the tests run from 2021 to 2026.

The t statistics are for the difference in profit lost as a share of the clairvoyant's profit.
"Products" treats products as independent. "Time" sums over products within blocks of four
calendar weeks and uses a Newey–West variance with four lags, which allows for shocks common to
all products.

## Data

The prices come from heisse-preise.io, an Austrian open-source grocery price comparison site
(github.com/badlogic/heissepreise, code under the MIT licence). The site crawls the online shops
of the large chains every day and publishes one file, latest-canonical.json (218 MB, downloaded
15 December 2026 into temp/austria-prices/download/), with each product's history of price records.

- The Billa crawler reads shop.billa.at and the Spar crawler reads the Interspar online shop, so
  these are online-shop prices. The histories include temporary reductions in about one week in six.
- The site's own records start in May 2023. Its histories for Billa and Spar from 2017 are credited to
  Dossier (an Austrian investigative outlet) and to @h43z, who runs another price tracker. How
  that earlier history was collected could not be checked (the tracker's page did not load).
- The site states no licence or terms for the data and says all information is without guarantee.
- Only Billa and Spar have long histories (April 2017 to December 2026). Every other chain in
  the file starts in mid-2023 and stops between 2023 and 2025.
- Spar's records have holes (August to September 2017, December 2018, May to August 2022, January
  to April 2025, and after 27 September 2026). Weeks inside a hole are left out.

The weekly series is the price in force each Saturday. The eligible products are those first
recorded before 2018, with a price change after May 2026 and at least 40 price records. That gives
1,816 products at Billa and 721 at Spar, and all of them were run.

| Chain | Products | Distinct prices in the first 117 weeks (quartiles) | Weeks on deal | Regular-price changes a year | Share with 6 or fewer levels |
|---|---|---|---|---|---|
| Billa | 1,816 | 3, 4, 5 | 14% | 1.3 | 94% |
| Spar | 721 | 3, 3, 5 | 17% | 2.4 | 93% |
| Dominick's (one store) | 280 | 7, 10, 13 | 11% | 3.7 | 23% |

## Main results

Price held 13 weeks, fixed costs. The last two columns give t over products / t over time.

**Billa, 1,816 products**

| Cost | SAA 2y | Window | Smooth | WPF11 | WPF22 | Rule | t WPF11 vs smooth |
|---|---|---|---|---|---|---|---|
| 0.0 | 59.8 | 36.8 | 37.6 | 33.1 | 33.1 | 38.6 | −20.7 / −7.4 |
| 0.3 | 57.0 | 27.4 | 28.6 | 24.1 | 23.8 | 24.6 | −34.0 / −7.9 |
| 0.5 | 55.4 | 21.5 | 22.5 | 18.0 | 17.9 | 17.8 | −40.5 / −9.1 |
| 0.6 | 54.4 | 18.6 | 19.4 | 15.4 | 15.5 | 15.3 | −38.0 / −7.1 |
| 0.7 | 52.7 | 16.1 | 16.6 | 13.4 | 13.6 | 13.4 | −31.1 / −7.1 |
| 0.8 | 50.6 | 14.1 | 14.4 | 12.0 | 12.4 | 12.3 | −21.6 / −6.0 |
| 0.9 | 52.8 | 14.5 | 13.8 | 12.4 | 13.0 | 13.1 | −12.0 / −4.0 |

**Spar, 721 products**

| Cost | SAA 2y | Window | Smooth | WPF11 | WPF22 | Rule | t WPF11 vs smooth |
|---|---|---|---|---|---|---|---|
| 0.0 | 64.7 | 47.5 | 45.4 | 41.8 | 40.9 | 57.2 | −8.5 / −2.4 |
| 0.3 | 63.5 | 39.9 | 37.9 | 35.8 | 35.5 | 41.0 | −5.7 / −3.0 |
| 0.5 | 59.7 | 31.2 | 30.7 | 28.9 | 28.8 | 30.5 | −5.4 / −1.4 |
| 0.6 | 57.1 | 27.7 | 26.4 | 24.7 | 24.3 | 25.8 | −5.1 / −1.3 |
| 0.7 | 54.3 | 23.7 | 22.3 | 20.7 | 20.0 | 21.8 | −7.5 / −2.7 |
| 0.8 | 51.3 | 20.0 | 18.0 | 17.7 | 17.0 | 19.2 | −1.5 / −1.0 |
| 0.9 | 54.2 | 20.3 | 16.8 | 17.4 | 17.0 | 20.4 | +2.3 / +0.6 |

At cost 0.5 SAA on all history loses 31% (Billa) and 28% (Spar) of the clairvoyant's profit.

**By year, cost 0.5.** Profit lost as a percentage of the clairvoyant's profit, in the order
smoothing / WPF11.

| Year | Billa | Spar |
|---|---|---|
| 2021 | 5.1 / 4.2 | 6.0 / 5.7 |
| 2022 | 8.4 / 6.5 | 12.7 / 10.2 |
| 2023 | 7.5 / 5.3 | 8.6 / 7.9 |
| 2024 | 5.7 / 4.5 | 7.0 / 6.7 |
| 2025 | 5.8 / 4.4 | 7.0 / 6.8 |
| 2026 | 8.3 / 7.7 | 11.3 / 12.5 |

## Checks at cost 0.5

Each cell is smoothing / WPF11. The number of products per chain
is in the row.

| Check | Billa | Spar |
|---|---|---|
| Products added after the first 600 (1,216 and 421) | 22.6 / 18.2 | 30.7 / 28.4 |
| Tuning on the last 26 weeks only (300) | 22.8 / 17.7 | 30.8 / 29.3 |
| Tuning on the last 104 weeks only (300) | 22.4 / 17.6 | 31.0 / 29.0 |
| One parameter per group of 50 products (300) | 22.9 / 17.8 | 31.0 / 29.4 |
| One parameter per product (all) | 25.4 / 21.4 | 31.2 / 28.3 |
| Cost tracks the regular price (300) | 18.4 / 14.2 | 26.8 / 24.5 |
| Price held 4 weeks (all) | 25.8 / 20.8 | 29.9 / 29.5 |
| Price held 1 week (300) | 43.0 / 37.9 | 21.4 / 21.4 |
| Pool of 52 weeks (150, 13-week regular price) | 22.5 / 18.7 | 32.4 / 29.3 |
| Pool of 208 weeks (50, 13-week regular price) | 19.9 / 16.7 | 24.1 / 22.7 |
| Products chosen on records before June 2019 (100) | 26.0 / 19.8 | 27.5 / 25.9 |
| Softened demand, 2% (50) | 21.6 / 17.1 | 28.0 / 24.3 |

Over the four phases of the four-weekly decision grid (100 products each) smoothing scores 23.1
to 25.9 at Billa and 29.0 to 30.6 at Spar, against 18.2 to 20.2 and 27.0 to 29.1 for WPF11. With
a 52-week pool the test starts in 2019 and WPF11 is ahead of smoothing in 2019 and 2020 at both chains.

## Where WPF does not win

- **The rule at Billa.** Charging the highest price of the last 4 weeks scores 17.8 at cost 0.5, level
  with WPF11 (18.0).
- **Spar's margin over smoothing is small.** It is about 6% lower loss with t over time of −1
  to −3. It is level at costs 0.8 and 0.9 and behind in 2026.
- **Dominick's (Chicago, 1989 to 1997, 279 single-store products).** Smoothing 36.8, WPF11 39.8,
  t +3 to +8 at costs 0 to 0.6.
- **Price held 1 week.** Last week's price is as good as anything.
- **Buyer's side and customer-loss costs.** Smoothing is ahead.
- **Survivors.** Products must still be changing price in 2026.

## Price levels, Dominick's and the synthetic experiments

The split that explains Dominick's best is the number of distinct prices a product shows in the
117 weeks before its first decision. Profit lost as a percentage of the clairvoyant's profit at
cost 0.5, smoothing / WPF11 (t, products), all three data sets pooled (300 Billa, 300 Spar, 279
Dominick's products).

| Distinct prices | 1 to 2 | 3 | 4 | 5 to 6 | 7 to 9 | 10 or more |
|---|---|---|---|---|---|---|
| Smoothing / WPF11 | 7.2 / 6.4 | 7.0 / 6.1 | 8.1 / 6.9 | 7.7 / 6.8 | 8.9 / 8.7 | 9.7 / 11.1 |
| t (products) | −3.1 (136) | −6.4 (173) | −6.5 (124) | −6.5 (197) | −0.6 (96) | +4.7 (152) |

Of the Dominick's products 54% have 10 or more levels and 23% have 6 or fewer. At Billa and Spar
93 to 94% have 6 or fewer. Dominick's also changes its regular price 3.7 times a year (Billa 1.3)
and uses 15 distinct discount depths per product (Billa 10, Spar 6). Its prices are closer to a
continuum than to a few levels. The Dominick's products with 6 or fewer levels, tuned on their own,
are level with smoothing (21.1 against 21.9 at cost 0.5), so levels are not the whole explanation.

The synthetic newsvendor experiments show the same direction. The table gives the ex post cost of
WPF against smoothing in per cent (data/ex-post-dimensions-and-modes-newsvendor.csv, negative
means WPF is cheaper).

| Modes | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 dimension | +12.1 | −1.2 | −1.6 | +1.1 | +1.4 | +0.9 | +0.5 | +0.6 | +0.6 | +0.4 |
| 3 dimensions | +11.9 | −2.1 | −4.2 | −0.7 | +0.4 | −0.5 | −1.3 | −1.1 | −0.4 | −0.1 |
| 6 dimensions | +12.9 | −1.7 | −4.2 | −1.7 | +0.4 | −0.8 | −1.6 | −1.5 | −0.6 | n/a |

The gain is largest at 2 to 3 modes and is within about 1% of smoothing from 9 modes on. In one
dimension, which is the case of a single price, WPF is ahead only at 2 to 3 modes. Both pictures
say that WPF needs a few separated levels. When the levels multiply, the nearest older price to a
new one is usually a different level, mass flows between levels, and recency weighting does as well.

## Other chains and countries

The same file holds two more chains with enough records, Spar Slovenia and Hofer (an Austrian
discounter), but only from June 2023 to November 2025. With about 125 weeks a first design cut the pool
to 26 or 52 weeks and left the first 5 decisions unscored, which leaves 10 to 16 scored decisions
per product. Billa and Spar cut to the same window are the control. Products need a first record
before September 2023, a record after May 2025 and at least 10 records.

Smoothing / WPF11 at cost 0.5, then t (products) of WPF11 against smoothing at the seven costs.

| Chain (products) | Pool 26 weeks | t at costs 0 to 0.9 | Pool 52 weeks | t at costs 0 to 0.9 |
|---|---|---|---|---|
| Billa, same window (300) | 36.2 / 26.6 | −0.9, −6.4, −8.2, −7.7, −3.3, +0.2, +1.8 | 32.4 / 22.8 | −0.8, −5.5, −7.0, −3.5, −2.6, −0.2, +0.4 |
| Spar, same window (300) | 77.7 / 78.1 | +4.1, −1.3, +0.3, +1.0, −1.7, +1.7, −0.9 | too short | |
| Spar Slovenia (267) | 45.9 / 50.5 | −1.0, −1.3, +3.4, +4.2, +4.2, +4.6, +4.8 | 41.0 / 41.8 | −0.9, +0.1, +0.6, −0.5, +2.3, +2.4, +3.1 |
| Hofer (197) | 60.5 / 68.4 | +2.0, +2.9, +5.7, +3.2, +2.9, +2.9, +4.3 | 55.7 / 67.1 | +2.5, +4.0, +5.4, +4.0, +3.6, +3.5, +4.3 |

The short design still finds the Billa win, so it is informative. It shows a tie at Spar and
smoothing ahead at Spar Slovenia and Hofer. Hofer changes its regular price 3.2 times a year and
is on deal in only 9% of weeks, which is close to one moving level. No reason was found for Spar
Slovenia, whose products have about as many levels as Billa's in that window (median 5).

Each data set can keep its own design, so the pool need not be cut. With every earlier price as
the pool (windows and smoothing reaching 110 weeks) the picture is the same at a 13-week hold.

| Chain (products) | Smoothing / WPF11 at cost 0.5 | t at costs 0 to 0.9 |
|---|---|---|
| Billa, same window (300) | 37.0 / 26.7 | −2.4, −6.2, −7.9, −6.1, −2.5, +1.2, +2.8 |
| Spar, same window (300) | 78.0 / 82.9 | −0.5, −1.1, +2.4, +1.0, −1.7, +1.1, −1.5 |
| Spar Slovenia (267) | 47.2 / 51.7 | −2.4, −0.2, +2.9, +3.8, +4.3, +5.6, +3.6 |
| Hofer (197) | 60.2 / 72.2 | +4.6, +4.4, +7.0, +5.8, +3.4, +3.2, +4.3 |

### Australia

hotprices.org is an Australian copy of the Austrian site. It publishes one file per chain in the
same format, and both were downloaded on 15 December 2026 (Coles 1.33 MB, Woolworths 1.84 MB).
Records run from 26 September 2023 to 8 December 2026. No licence is stated. Products need a
first record before June 2024, a record after May 2026 and at least 10 records, which gives 458
products at Coles and 1,027 at Woolworths (a random 250 were run). Series have 130 to 165 weeks.
The pool is every earlier price, the first decision is at week 57, the regular price is the
highest of the last 4 weeks and the first 5 decisions are unscored. Tuning is shared as before.

13-week hold. Scores with SAA on every earlier price = 100, then t over products.

| Cost | Coles smoothing / WPF11 | t WPF11 vs smoothing | Woolworths smoothing / WPF11 | t WPF11 vs smoothing |
|---|---|---|---|---|
| 0.0 | 83.2 / 84.4 | +0.6 | 76.2 / 73.3 | −1.3 |
| 0.3 | 75.0 / 72.9 | −1.6 | 67.6 / 61.4 | −3.5 |
| 0.5 | 63.2 / 59.0 | −3.6 | 50.4 / 45.4 | −3.3 |
| 0.6 | 54.0 / 50.0 | −3.9 | 40.8 / 36.5 | −4.0 |
| 0.7 | 48.2 / 44.4 | −3.9 | 34.1 / 32.1 | −1.9 |
| 0.8 | 38.7 / 36.6 | −2.2 | 29.8 / 29.7 | −0.1 |
| 0.9 | 28.3 / 30.0 | +1.7 | 23.1 / 25.3 | +1.3 |

With a 4-week hold the t statistics of WPF11 against smoothing are −5.8, −1.9, −6.5, −7.0, −5.6,
−5.9, −2.4 at Coles and −3.5, −5.5, −6.3, −5.3, −1.8, +0.9, −0.2 at Woolworths. WPF11 is ahead of
smoothing at costs 0.3 to 0.7 in both chains and level or behind at 0.9.
Both chains run deals in about 30% of weeks and change the regular price about once a year, with
a median of 5 distinct prices in the first 117 weeks.

Pooling Billa, Spar, Dominick's, Spar Slovenia, Hofer and Coles by distinct prices in the first
117 weeks, the t statistics of WPF11 against smoothing at cost 0.5 are −12.1 (2 or fewer, 575
products), −11.9 (3, 783), −12.9 (4, 660), −7.7 (5 to 6, 910), +2.9 (7 to 9, 425) and +3.5 (10 or
more, 236). The count of levels explains the losses on products with many levels in every chain.
It does not explain Hofer and Spar Slovenia, where smoothing is ahead at every count of levels.

Cavallo's data for "Scraped Data and Sticky Prices" (Harvard Dataverse, doi:10.7910/DVN/IAH6Z6)
hold daily online prices from Argentina, Brazil, Chile, Colombia and the USA for 2007 to 2010,
in files of 0.3 to 1.0 GB per country. The download needs a guestbook form, so it was not made.

## Twelve more chains, tuning and WPF22 (17 December 2026)

The same test was run on four Hong Kong chains and eight Canadian grocers. Over all 19 chains WPF11
beats smoothing at 4, loses at 8 and is level at 7 (|t| below 2 over products), at cost 0.5 and a
13-week hold. It beats equal weights on every earlier price at all 19. Scores as above.

| Chain (products) | Smoothing | WPF11 | WPF22 | t WPF11 vs smoothing | t WPF22 vs smoothing |
|---|---|---|---|---|---|
| Watsons, Hong Kong (100) | 40.7 | 45.3 | 45.4 | +2.9 | +2.7 |
| Aeon, Hong Kong (36) | 30.9 | 37.8 | 36.0 | +4.0 | +3.1 |
| ParknShop, Hong Kong (147) | 34.3 | 41.7 | 41.2 | +5.0 | +5.0 |
| Jasons, Hong Kong (149) | 43.6 | 46.0 | 45.9 | +1.7 | +1.5 |
| Loblaws, Canada (144) | 65.2 | 67.7 | 64.3 | +1.8 | -0.6 |
| No Frills, Canada (148) | 88.8 | 89.3 | 91.1 | +0.3 | +1.4 |
| Metro, Canada (146) | 78.5 | 83.9 | 85.5 | +2.2 | +2.8 |
| Walmart, Canada (146) | 72.3 | 75.0 | 70.7 | +2.1 | -0.8 |
| Save-On-Foods, Canada (143) | 82.9 | 85.5 | 85.9 | +0.9 | +1.1 |
| Voila, Canada (146) | 69.6 | 65.7 | 67.6 | -1.8 | -1.0 |
| T&T, Canada (89) | 48.9 | 49.3 | 45.0 | +0.2 | -1.6 |
| Galleria, Canada (121) | 51.3 | 53.1 | 54.0 | +1.0 | +1.4 |

Hong Kong uses the Billa design (last 104 weeks, 25 unscored decisions). Canada uses the design of
the short Austrian chains (every earlier price from 26 weeks, 5 unscored decisions, about 14 to 21
scored). Products are random samples of up to 150 per chain.

**Tuning.** Where WPF loses, the best single penalty in hindsight also loses to the best smoothing
in hindsight (cost 0.5, smoothing / WPF11 / WPF22): Dominick's 36.5 / 39.8 / 40.1, Spar Slovenia
44.3 / 47.7 / 49.0, Hofer 59.7 / 69.1 / 69.0, Watsons 40.7 / 44.8 / 43.5, ParknShop 34.2 / 41.7 /
40.8, Metro 77.0 / 83.1 / 83.2. Finer grids (smoothing as well) leave Hofer a loss (59.6 / 71.2 /
68.7 tuned) and bring Spar Slovenia close to level (49.0 / 49.7 / 50.7 tuned). T&T is the one chain
where tuning costs WPF a lead (hindsight 46.3 / 42.0 / 40.1).

**What separates the chains.** Pooled over products, WPF11 is ahead of smoothing when the regular
price changed fewer than 1.5 times a year before the first decision and behind when it changed more
than 2.5 times, with or without Billa. This does not create new wins. Outside Billa, Spar, Coles and
Woolworths the stable products are level (smoothing 8.5, WPF11 8.7, t +1.7, 517 products).

**Swedish medicine auctions.** Firms bid a price by the end of month t - 2 for month t and the
lowest becomes the product of the month. 40 random groups of 318, 2018 to 2026, unit cost 0,
equal weights = 100: smoothing 84.3, WPF11 97.5, WPF22 98.7. Winning prices take about 86 values
in 108 months, so there are no levels to return to.

Data: Hong Kong Consumer Council price watch through the data.gov.hk archive (one file a week, 280 MB),
Project Hammer (567 MB), TLV lists of periodens vara (73 MB). Files in temp/hong-kong-prices,
temp/canada-prices and temp/medicine-auctions. Tables in temp/bidding/out/tuning-check.txt,
product-split-19-chains*.txt and chain-features*.txt. Walmart prices read in cents were divided by 100.

## Precedent in the literature

The objective x·1{ξ ≥ x} with samples of ξ is the standard problem of pricing from samples, and
SAA on the raw samples is its default policy (often called empirical revenue maximisation).

- Besbes, Ma and Mouchtaki, "Beyond IID: data-driven decision-making in heterogeneous
  environments" (NeurIPS 2022 and Management Science, arXiv:2206.09642). Past samples come from
  different distributions near the future one. For pricing with g(x, ξ) = x·1{ξ ≥ x} they show
  that SAA has vanishing regret under Kolmogorov heterogeneity and fails under Wasserstein
  heterogeneity, where a deflated SAA price is rate optimal. For the newsvendor SAA does not fail.
- Allouah, Bahamou and Besbes, "Pricing with samples" (Operations Research 70(2), 2022).
- Friedman, "A competitive-bidding strategy" (Operations Research 4(1), 1956). Uses rivals' past
  bidding patterns to choose the bid of highest expected profit.
- Bid shading in first-price advertising auctions learns the distribution of the minimum bid to
  win from logs and maximises expected surplus, which is the buyer's side of the same problem
  (for example Gligorijevic et al., arXiv:2009.01360).

In those papers ξ is a customer's willingness to pay or a rival's bid. Here it is the rival's
shelf price. No paper was found that runs SAA on a rival's raw shelf-price history, so the
application looks new, though the search was short.

## Other problems tried in the same search

- Purchase timing on the same Billa prices (buy within 8 weeks). Smoothing 75.9, WPF11 85.8,
  with SAA at 100.
- Season capacity on 8 IMF commodity families. Small stakes and no pattern.
- Cheapest of three comparable products, and the same product at both chains on raw prices. Ties.

## Files

Everything is under temp/, which git ignores.

| Path | Contents |
|---|---|
| temp/austria-prices/download/latest-canonical.json | the downloaded file (218 MB) |
| temp/austria-prices/prices-*.jls | weekly series by sample (name => prices) |
| source/pricing/prepare-austria.py, collect-austria.jl | build the weekly series |
| source/pricing/screen-rival-price.jl | prices and profits of every method and parameter at every decision |
| source/pricing/pooled-general.jl | shared tuning (TUNE, WARM, LEVELS, HORIZON, RULE, DUMP in the environment) |
| source/pricing/final-table.jl | the tables above from the dumps |
| source/pricing/time-clustered.jl, by-year.jl, levels-split.jl | t over time, by year, by price levels |
| source/pricing/report-rival-price.jl | tuning per product |
| source/pricing/prepare-short-chain.py, describe-series.jl, stores-range.py | short chains, series descriptions, record dates per chain |
| source/pricing/queue-*.sh | the exact commands of every run |
| temp/bidding/out/rival-*.jls | saved runs (about 42 GB) |
| temp/bidding/out/final-tables-*.txt, summary-*.txt | every table |
| temp/bidding/out/example-pricing-billa.png | one Billa product with each method's price |
| temp/bidding/dumps/*.jls | tuned results per run (133 MB), read by final-table.jl |

The main tables are rebuilt as follows.

```bash
python3 -I source/pricing/prepare-austria.py temp/austria-prices/download/latest-canonical.json billa 300 1 weekly.txt
julia source/pricing/collect-austria.jl weekly.txt temp/austria-prices/prices-billa-aa.jls
LOOKBACK=4 julia source/pricing/screen-rival-price.jl temp/austria-prices/prices-billa-aa.jls 104 4
DUMP=temp/bidding/dumps/billa.jls julia source/pricing/pooled-general.jl temp/bidding/out/rival-billa-*-look4-N104-every4.jls
julia source/pricing/final-table.jl temp/bidding/dumps/billa.jls
```

Spar needs OBSERVED=1 in front of the first command so that the weeks inside its holes are left out.

Later additions (15 December). temp/australia-prices holds the Australian files and series.
source/pricing/prepare-hotprices.py and inspect-hotprices.py build and describe them, and
temp/bidding/out/final-tables-australia.txt and final-tables-short-chains-all-history-pool.txt
hold the tables. source/pricing/modality-explore.jl and modality-pricing.jl split WPF11's gain by
counts of price levels. Rebuild Australia with

    EXPAND=1 GRIDN=160 EXTRA=60 LOOKBACK=4 julia source/pricing/screen-rival-price.jl temp/australia-prices/prices-coles.jls 52 4
    WARM=5 HORIZON=13 DUMP=temp/bidding/dumps/coles-expand-hold13.jls julia source/pricing/pooled-general.jl temp/bidding/out/rival-coles-look4-expand-N52-every4.jls
