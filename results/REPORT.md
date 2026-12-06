# quantlab research report — 2026-12-05 16:50

Families tested: 17 · total parameter sets (trials): 656 · passed research gates: 0 · validated: 0

| Family | Researcher | Trials | Best params | IS Sharpe | OOS Sharpe | OOS CAGR | OOS MaxDD | DSR | Research | Validator |
|---|---|---|---|---|---|---|---|---|---|---|
| xs_momentum | equity_factors | 48 | [63, 0, 5, 'none'] | 1.52 | 1.09 | 26.8% | -20.3% | 0.80 | FAIL | — |
| low_volatility | equity_factors | 18 | [60, 10, 'none'] | 1.28 | 0.80 | 9.0% | -20.5% | 0.03 | FAIL | — |
| short_term_reversal | equity_factors | 18 | [5, 5, 10] | 0.87 | 1.22 | 28.0% | -32.7% | 0.19 | FAIL | — |
| near_52w_high | equity_factors | 12 | [5, 'none', 126] | 0.94 | 0.33 | 4.4% | -29.7% | 0.10 | FAIL | — |
| rsi2_mean_reversion | equity_factors | 24 | [15, 100, 10, 5] | 0.66 | 0.28 | 3.3% | -33.3% | 0.00 | FAIL | — |
| nifty_trend | equity_factors | 12 | ['dual', 50] | 1.11 | 0.64 | 5.9% | -14.4% | 0.93 | FAIL | — |
| nifty_turn_of_month | equity_factors | 16 | [4, 5] | 1.15 | 0.69 | 6.0% | -15.8% | 0.97 | FAIL | — |
| orb_index_futures | intraday_index | 48 | ['NIFTY', 15, 'mid', 'long'] | 0.23 | -3.06 | -12.6% | -23.6% | 0.14 | FAIL | — |
| gap_fade_follow | intraday_index | 36 | ['NIFTY', 0.8, 'follow', 120] | 0.75 | -0.05 | -0.1% | -2.6% | 0.11 | FAIL | — |
| intraday_momentum | intraday_index | 16 | ['NIFTY', 60, 60, 0.25] | -1.26 | -1.45 | -4.4% | -9.4% | 0.00 | FAIL | — |
| trend_day_continuation | intraday_index | 12 | ['NIFTY', 150, 0.2] | 0.79 | -0.51 | -1.7% | -5.5% | 0.58 | FAIL | — |
| short_straddle_nifty | options_premium | 72 | [45, 0.25, 'expiry', 'breakeven'] | 2.00 | -0.23 | -1.7% | -11.2% | 0.46 | FAIL | — |
| short_strangle_nifty | options_premium | 72 | [45, 0.01, None, 'expiry'] | 1.07 | -0.03 | -0.9% | -16.5% | 0.02 | FAIL | — |
| iron_fly_nifty | options_premium | 54 | [5, 0.03, 0.6, 'expiry'] | 0.43 | 0.34 | 6.0% | -21.4% | 0.00 | FAIL | — |
| short_straddle_banknifty | options_premium | 72 | [45, 0.25, 'expiry', 'breakeven'] | 1.09 | -0.78 | -3.0% | -5.8% | 0.21 | FAIL | — |
| short_strangle_banknifty | options_premium | 72 | [5, 0.01, 0.6, 'expiry'] | 1.19 | 0.29 | 0.9% | -3.9% | 0.30 | FAIL | — |
| iron_fly_banknifty | options_premium | 54 | [5, 0.02, 0.6, 'expiry'] | 0.69 | -1.19 | -29.1% | -53.8% | 0.00 | FAIL | — |

## Portfolio proposal
```
{
 "strategies": [],
 "note": "nothing validated: no capital allocated"
}
```

## Data
```
{
 "inventory": {
  "daily_stocks": {
   "rows": 247637,
   "symbols": 105,
   "from": "2016-09-12",
   "to": "2026-09-10",
   "jumps_over_25pct": 21,
   "survivorship_bias": "today's large caps only"
  },
  "options_nifty": {
   "present": true,
   "mb": 113.9
  },
  "options_banknifty": {
   "present": true,
   "mb": 54.8
  },
  "index_1m_NIFTY": {
   "rows": 486050,
   "from": "2021-05-24",
   "to": "2026-07-02"
  },
  "index_1m_BANKNIFTY": {
   "rows": 486861,
   "from": "2021-05-27",
   "to": "2026-07-02"
  }
 }
}
```