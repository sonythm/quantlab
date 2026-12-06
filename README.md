# quantlab

Offline strategy research for SBAT (NSE: NIFTY/BANKNIFTY options and futures, large caps, small/mid caps).

- `ql.py`: metrics, Indian trading costs (2026 STT), deflated Sharpe, family evaluation and pass/fail gates, ledger
- `fam_*.py`: strategy families; `big_search*.py`, `scan_*.py`: large searches; `smid_plateau.py`, `smid_fix_check.py`: outside-review follow-ups
- `results/`: ledger.jsonl (append-only; use `ql.ledger_latest()`), one JSON per family, best-run returns
- `PLAN_search.md`: the protocol for big searches (lockbox, multiple-testing correction)
- `data/` is not in git (market data, re-download with `dl_*.py` / `build_*.py`)

Verdicts and explanations for a non-specialist are in the SBAT repo under `seed_data/research/README.txt`.
