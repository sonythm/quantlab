"""The quantlab agent team. Each agent has one area of expertise and talks only through the bus.

Pipeline (topics):
  orchestrator  -> run.start
  DataAgent     -> data.ready            (dataset inventory + quality checks)
  Researchers   -> research.result       (one per strategy family, PASS or FAIL, with evidence)
  ValidatorAgent-> validation.result     (independent robustness tests on every PASS)
  RiskAgent     -> portfolio.proposal    (correlation-aware risk budget for validated strategies)
  ExecutionAgent-> execution.plan        (paper-only order plan; live trading is OFF by design)
  ReporterAgent -> report.written
Any agent failure -> agent.error (logged; the team continues).

Agents are deterministic code. No language model makes a trade decision anywhere in this team.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd

from .bus import ROOT, Bus, Message
import paths

RES = os.path.join(ROOT, "results")


class Agent:
    name = "agent"
    expertise = ""
    listens: tuple[str, ...] = ()

    def __init__(self, bus: Bus, cfg: dict):
        self.bus, self.cfg = bus, cfg
        for t in self.listens:
            bus.subscribe(t, self.name, self.on)

    def say(self, topic, payload, reply_to=None):
        return self.bus.publish(topic, self.name, payload, reply_to)

    def on(self, m: Message):
        raise NotImplementedError


# ---------------------------------------------------------------- data
class DataAgent(Agent):
    name = "data"
    expertise = "Dataset inventory, freshness and integrity checks (gaps, duplicates, corporate-action jumps)."
    listens = ("run.start",)

    def on(self, m):
        inv = {}
        d = pd.read_parquet(os.path.join(ROOT, "data", "daily.parquet"))
        r = d.sort_values(["sym", "date"]).groupby("sym").c.pct_change()
        inv["daily_stocks"] = {"rows": len(d), "symbols": int(d.sym.nunique()), "from": str(d.date.min())[:10], "to": str(d.date.max())[:10],
                               "jumps_over_25pct": int((r.abs() > 0.25).sum()), "survivorship_bias": "today's large caps only"}
        for sym in ("nifty", "banknifty"):
            p = os.path.join(ROOT, "data", f"opt_{sym}.pkl")
            inv[f"options_{sym}"] = {"present": os.path.isfile(p), "mb": round(os.path.getsize(p) / 1e6, 1) if os.path.isfile(p) else 0}
        for sym in ("NIFTY", "BANKNIFTY"):
            p = f"{paths.TRADE}/1min_clean/index/{sym}.parquet"
            x = pd.read_parquet(p, columns=["timestamp"])
            inv[f"index_1m_{sym}"] = {"rows": len(x), "from": str(x.timestamp.min())[:10], "to": str(x.timestamp.max())[:10]}
        self.say("data.ready", {"inventory": inv}, m.id)


# ---------------------------------------------------------------- researchers
class Researcher(Agent):
    module = ""
    families: tuple = ()
    listens = ("data.ready",)

    needs: tuple = ()  # inventory keys that must be present, else this researcher skips

    def on(self, m):
        inv = m.payload.get("inventory", {})
        missing = [k for k in self.needs if not (inv.get(k) or {}).get("present", True)]
        if missing:
            self.say("research.skipped", {"researcher": self.name, "reason": f"data missing: {', '.join(missing)}"}, m.id)
            return
        mod = importlib.import_module(self.module)
        for fam, args in self.families:
            try:
                res = getattr(mod, fam)(*args)
            except Exception as exc:  # one broken family must not take the others down
                import traceback
                self.say("research.error", {"researcher": self.name, "family": fam, "error": repr(exc)[:400], "trace": traceback.format_exc()[-800:]}, m.id)
                continue
            slim = {k: v for k, v in res.items() if k != "all"}
            self.say("research.result", {"researcher": self.name, "oos_start": mod.SP.oos_start, "result": slim}, m.id)


class EquityFactorAgent(Researcher):
    name = "equity_factors"
    expertise = "Cross-sectional stock selection: momentum, low volatility, reversal, 52-week high, mean reversion; index timing."
    module = "fam_daily"
    families = (("fam_xs_momentum", ()), ("fam_low_vol", ()), ("fam_st_reversal", ()), ("fam_high52", ()),
                ("fam_rsi2_meanrev", ()), ("fam_index_trend", ()), ("fam_turn_of_month", ()))


class IntradayIndexAgent(Researcher):
    name = "intraday_index"
    expertise = "Intraday NIFTY/BANKNIFTY futures: opening-range breakout, gaps, intraday momentum, trend days, mean reversion."
    module = "fam_intraday"
    families = (("fam_orb", ()), ("fam_gap", ()), ("fam_intraday_momentum", ()), ("fam_trend_day", ()))


class OptionsPremiumAgent(Researcher):
    name = "options_premium"
    expertise = "Selling index option premium intraday: straddles, strangles, iron flies with stop-losses."
    module = "fam_options"
    needs = ("options_nifty", "options_banknifty")
    families = (("fam_straddle", ("nifty",)), ("fam_strangle", ("nifty",)), ("fam_ironfly", ("nifty",)),
                ("fam_straddle", ("banknifty",)), ("fam_strangle", ("banknifty",)), ("fam_ironfly", ("banknifty",)))


# ---------------------------------------------------------------- validator (the skeptic)
class ValidatorAgent(Agent):
    name = "validator"
    expertise = "Independent skeptic: re-tests every PASS with bootstrap, sub-period consistency and concentration checks."
    listens = ("research.result",)

    def on(self, m):
        res = m.payload["result"]
        fam = res["family"]
        if res["verdict"] != "PASS":
            self.say("validation.result", {"family": fam, "validated": False, "reason": "failed research gates", "failed": [k for k, v in res["checks"].items() if v is False]}, m.id)
            return
        r = pd.read_parquet(os.path.join(RES, "returns", f"{fam}.parquet"))["r"]
        bench_used = bool(res.get("bench_oos"))
        if bench_used:  # test what the gate tested: return in excess of the equal-weight benchmark
            b = pd.read_parquet(os.path.join(RES, "bench_ew.parquet"))["ew"].reindex(r.index).fillna(0.0)
            r = r - b
        oos = r[r.index >= pd.Timestamp(m.payload["oos_start"])]
        tests = {}
        # 1. stationary block bootstrap of the OOS mean (block 10 days, 5000 draws)
        rng = np.random.default_rng(7)
        x = oos.values
        n, b = len(x), 10
        means = []
        for _ in range(5000):
            idx = np.concatenate([np.arange(s, s + b) % n for s in rng.integers(0, n, n // b + 1)])[:n]
            means.append(x[idx].mean())
        p = float((np.array(means) <= 0).mean())
        alpha = 0.05 / max(1, self.cfg.get("families_total", 1))  # lab-wide (Bonferroni) correction
        tests["bootstrap_p_oos_mean<=0 (vs " + ("benchmark" if bench_used else "zero") + f", alpha {alpha:.4f})"] = {"value": p, "pass": p < alpha}
        # 2. consistency: share of OOS quarters with positive return
        q = (1 + oos).groupby(oos.index.to_period("Q")).prod() - 1
        share = float((q > 0).mean()) if len(q) else 0.0
        tests["positive_oos_quarters"] = {"value": share, "pass": share >= 0.6}
        # 3. concentration: best OOS month's share of total OOS profit
        mo = oos.groupby(oos.index.to_period("M")).sum()
        conc = float(mo.max() / mo[mo > 0].sum()) if (mo > 0).any() else 1.0
        tests["best_month_share_of_profit"] = {"value": conc, "pass": conc < 0.35}
        # 4. worst single day vs average year (tail risk)
        worst = float(oos.min())
        tests["worst_day"] = {"value": worst, "pass": worst > -0.10}
        ok = all(t["pass"] for t in tests.values())
        self.say("validation.result", {"family": fam, "validated": ok, "tests": tests, "research": res}, m.id)


# ---------------------------------------------------------------- risk
class RiskAgent(Agent):
    name = "risk"
    expertise = "Portfolio construction: correlation, inverse-volatility risk budget, volatility target, drawdown kill-switches."
    listens = ("validation.result", "research.done")

    def __init__(self, bus, cfg):
        super().__init__(bus, cfg)
        self.validated: list[str] = []

    def on(self, m):
        if m.topic == "validation.result":
            if m.payload["validated"]:
                self.validated.append(m.payload["family"])
            return
        if not self.validated:
            self.say("portfolio.proposal", {"strategies": [], "note": "nothing validated: no capital allocated"}, m.id)
            return
        R = pd.concat({f: pd.read_parquet(os.path.join(RES, "returns", f"{f}.parquet"))["r"] for f in self.validated}, axis=1).fillna(0.0)
        R.index = pd.to_datetime(R.index)
        R = R[R.index >= max(R.apply(lambda s: s.ne(0).idxmax()))]
        vol = R.std() * math.sqrt(252)
        w = (1 / vol) / (1 / vol).sum()
        port = (R * w).sum(axis=1)
        scale = self.cfg.get("vol_target", 0.12) / (port.std() * math.sqrt(252))
        port = port * scale
        import ql
        mets = {}
        for f in self.validated:
            mets[f] = ql.metrics(R[f])
        corr = R.corr().round(2).to_dict()
        self.say("portfolio.proposal", {
            "strategies": self.validated, "weights": (w * scale).round(4).to_dict(), "vol_target": self.cfg.get("vol_target", 0.12),
            "portfolio_full_period": ql.metrics(port), "correlation": corr, "per_strategy": mets,
            "kill_switch": "pause a strategy when its live drawdown exceeds 1.5x its worst backtest drawdown, or 3 losing months in a row; resume only after review",
        }, m.id)
        port.to_frame("r").to_parquet(os.path.join(RES, "portfolio.parquet"))


# ---------------------------------------------------------------- execution (paper only)
class ExecutionAgent(Agent):
    name = "execution"
    expertise = "Turns the approved portfolio into an order plan. PAPER ONLY: live orders need a separate, explicit human switch."
    listens = ("portfolio.proposal",)

    def on(self, m):
        live = bool(self.cfg.get("live_trading", False))
        plan = {"mode": "LIVE" if live else "PAPER", "strategies": m.payload.get("strategies", []), "weights": m.payload.get("weights", {}),
                "rules": ["Every order is sized from the weights and the account capital at the start of day.",
                          "Orders are limit orders at the mid +/- 1 tick; unfilled after 60s -> re-quote once, then skip.",
                          "No order is sent if the strategy is paused by the risk kill-switch or data is stale (>2 min)."]}
        if live:
            plan["blocked"] = "live trading requested but this build only produces paper plans"
        self.say("execution.plan", plan, m.id)


# ---------------------------------------------------------------- reporter
class ReporterAgent(Agent):
    name = "reporter"
    expertise = "Writes the human-readable research report from the bus log."
    listens = ("execution.plan",)

    def on(self, m):
        H = self.bus.history
        inv = next((x.payload for x in H if x.topic == "data.ready"), {})
        results = [x.payload["result"] for x in H if x.topic == "research.result"]
        vals = {x.payload["family"]: x.payload for x in H if x.topic == "validation.result"}
        port = next((x.payload for x in H if x.topic == "portfolio.proposal"), {})
        errs = [x.payload for x in H if x.topic == "agent.error"]
        errs += [{"agent": x.payload.get("researcher"), "error": f"{x.payload.get('family', '')} {x.payload.get('error', x.payload.get('reason'))}"} for x in H if x.topic in ("research.error", "research.skipped")]
        L = [f"# quantlab research report — {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Families tested: {len(results)} · total parameter sets (trials): {sum(r['trials'] for r in results)} · "
             f"passed research gates: {sum(r['verdict']=='PASS' for r in results)} · validated: {sum(v.get('validated', False) for v in vals.values())}", "",
             "| Family | Researcher | Trials | Best params | IS Sharpe | OOS Sharpe | OOS CAGR | OOS MaxDD | DSR | Research | Validator |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in H:
            if x.topic != "research.result":
                continue
            r = x.payload["result"]
            v = vals.get(r["family"], {})
            L.append(f"| {r['family']} | {x.payload['researcher']} | {r['trials']} | {r['best_params']} | {r['is']['sharpe']:.2f} | {r['oos']['sharpe']:.2f} | "
                     f"{r['oos']['cagr']*100:.1f}% | {r['oos']['mdd']*100:.1f}% | {r['dsr_is']:.2f} | {r['verdict']} | {'VALIDATED' if v.get('validated') else '—'} |")
        L += ["", "## Portfolio proposal", "```", json.dumps({k: v for k, v in port.items() if k not in ("correlation", "per_strategy")}, indent=1, default=float), "```"]
        if errs:
            L += ["", "## Agent errors", *[f"- {e['agent']}: {e['error']}" for e in errs]]
        L += ["", "## Data", "```", json.dumps(inv, indent=1), "```"]
        path = os.path.join(RES, "REPORT.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(L))
        self.say("report.written", {"path": path}, m.id)


# ---------------------------------------------------------------- orchestrator
class Orchestrator:
    """Wires the team, starts a run, and signals the risk agent when all research is in."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = {"vol_target": 0.12, "live_trading": False,
                    **(cfg or {})}
        self.bus = Bus(retries=0)
        self.cfg["families_total"] = sum(len(c.families) for c in (EquityFactorAgent, IntradayIndexAgent, OptionsPremiumAgent))
        self.team = [DataAgent(self.bus, self.cfg), EquityFactorAgent(self.bus, self.cfg), IntradayIndexAgent(self.bus, self.cfg),
                     OptionsPremiumAgent(self.bus, self.cfg), ValidatorAgent(self.bus, self.cfg), RiskAgent(self.bus, self.cfg),
                     ExecutionAgent(self.bus, self.cfg), ReporterAgent(self.bus, self.cfg)]

    def run(self):
        self.bus.publish("run.start", "orchestrator", {"at": datetime.now().isoformat(timespec="seconds"), "team": {a.name: a.expertise for a in self.team}})
        self.bus.run()
        self.bus.publish("research.done", "orchestrator", {})
        self.bus.run()
        return self.bus.history
