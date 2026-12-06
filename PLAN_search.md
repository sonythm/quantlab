# Plan: large permutation search that can still give a genuine result

Written 2026-12-06. Read this before running any big search in quantlab.

## Why a plain "try every combination" fails
Testing thousands of rule combinations and keeping the best guarantees a winner by luck. Each extra try
raises the bar the winner must clear. So the search is allowed, but only inside the protocol below.

## Protocol (fix it BEFORE running, do not change after seeing results)
1. **Lockbox data nobody has looked at.** All of 2024-07..2026-07 has been looked at many times, so it
   is no longer a clean test. The clean data is what came after the last look:
   - daily NSE stocks / indices 2026-07-03 .. today (download via Kite historical in SBAT, `panel_refresh`);
   - option minute data after 2026-07-02 is NOT held, so options can only be searched on old data and
     then judged by the SBAT paper books going forward.
   Freeze the lockbox start date in this file before downloading. Open it ONCE, at the end.
2. **Search space written down first.** One grid, e.g. for daily equity:
   signal {momentum 21/63/126/252 skip 0/21, reversal 3/5/10, low-vol 60/120, 52w-high proximity,
   delivery %, OI change} x combine {single, pairs} x top-N {10, 20, 30} x rebalance {weekly, monthly}
   x filter {none, Nifty>100dma, VIX<70th pct} x universe {Nifty 100, 200, smid}.
   Count the trials N exactly (likely 2,000-10,000).
3. **Search on 2021-05..2024-06 only.** Rank by Sharpe after costs.
4. **Multiple-testing correction with the true N.** Deflated Sharpe (ql.deflated_sharpe with all N
   Sharpes) and a White Reality Check / Hansen SPA bootstrap on the top 50. Keep only rules with
   DSR >= 0.95 and SPA p < 0.05.
5. **Then the old out-of-sample (2024-07..2026-07)** as a second filter: gates as in ql.evaluate_family.
6. **Then the lockbox, once**: at most 3 survivors, pre-named. Pass = positive and Sharpe within half of
   the in-sample value. Anything else = fail, no re-run.
7. **Survivors go to SBAT paper**, frozen, judged after 6-12 months.

## What to expect
Most likely result: zero or one survivor. That is a genuine answer, not a failure of effort.
Compute is cheap (vectorised pandas, minutes per 1,000 trials); the limit is clean data, not power.

## Run 1 (2026-12-06, big_search.py search): large-cap daily, 1,638 trials
IS 2017-10..2022-12, OOS 2023-01..2026-09-10, active return vs equal weight. Best IS info ratio 1.09,
reality-check p 0.47, DSR 0.17. Median IS IR -0.34, OOS -0.63. Survivors: 0. Lockbox NOT opened
(2026-09-11..2026-12-04 in the SBAT seed panel is still clean). Do not re-run this grid with tweaks.

## Run 2 (2026-12-06, big_search_smid.py): small+mid caps, 1,638 trials
Best IS IR 1.47, reality-check p 0.11, DSR 0.08 -> 0 formal survivors. But family-level picture is consistent:
all top-15 IS rules are 6-12 month momentum, top 30-50, monthly, no filter; 98% of top-50 IS are positive OOS;
IS-OOS rank corr 0.78; OOS ~42-48% CAGR vs bench 28.7%; survivorship stress IR stays ~0.4-0.9.
No clean lockbox (OOS seen). Conclusion: keep the existing SBAT smid momentum paper book unchanged; forward is the test.
