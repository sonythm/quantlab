# quantlab

Offline strategy research for SBAT (NSE: NIFTY/BANKNIFTY options and futures, large caps, small/mid caps).

- `ql.py`: metrics, Indian trading costs (2026 STT), deflated Sharpe, family evaluation and pass/fail gates, ledger
- `fam_*.py`: strategy families; `big_search*.py`, `scan_*.py`: large searches; `smid_plateau.py`, `smid_fix_check.py`: outside-review follow-ups
- `results/`: ledger.jsonl (append-only; use `ql.ledger_latest()`), one JSON per family, best-run returns
- `PLAN_search.md`: the protocol for big searches (lockbox, multiple-testing correction)
- `data/` is not in git (market data, re-download with `dl_*.py` / `build_*.py`)

Verdicts and explanations for a non-specialist are in the SBAT repo under `seed_data/research/README.txt`.

## Re-run with the latest code (2026-12-06)

- `fam_smid.py` momentum now uses the corrected simulation (`simulate` / `tgt_momentum` / `tgt_bench`, moved here from
  `smid_fix_check.py`, which now imports them): buy-and-hold drift, costs on actual turnover, last partial month dropped,
  unmasked signal, 4x4 neighbour grid (lookback 63/126/189/252 x top 15/20/25/30). The other smid families pass
  `neighbours=` too. Re-running reproduces `smid_review2.json`: smid_all_xs_momentum PASS, best 126/15, OOS Sharpe 1.86,
  active IR 1.54, DSR 0.95, neighbour median 1.60. smid_mid / smid_small momentum still FAIL (DSR 0.78 / 0.89).
- 2026 futures STT: `ql.futures_cost` accepts a date array and `ql.futures_stt_extra` gives the extra cost; the
  flat-cost futures families (fam_daily index trend / turn-of-month, fam_overnight, fam_flow, fam_forum, fam_intraday,
  fam_popular, and fam_popular2 via fam_forum) now add it from 2026-04-01. Before this they used the flat 0.045% only.
- All option / futures families and fam_smid re-run (ledger has fresh lines). No verdict changed; option results move by
  <= 0.01 Sharpe, futures ones by up to 0.22 Sharpe (all already FAIL). New: intraday_mean_reversion (FAIL).
- `smid_circuit_catchup.py` -> `results/smid_circuit_catchup.json`: the SBAT upper-circuit catch-up rule on daily
  data (new name gapping up >= +4.9% at the open = un-buyable, the smid_plateau.py convention). Frozen rule 126/skip 21/top 30,
  OOS: none SR 1.83 CAGR 49.1% IR 1.54; skip-to-cash 1.83 / 48.5% / 1.50 (11 blocked buys); skip + 2-day catch-up
  1.82 / 48.9% / 1.52 (10 of 11 caught). MDD -26.8% in all three. Across the 4x4 grid every cell still beats the benchmark.
