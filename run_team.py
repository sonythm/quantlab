"""Run the full agent team: data -> research -> validation -> risk -> execution plan -> report."""
import sys
sys.path.insert(0, ".")
from agents.team import Orchestrator

hist = Orchestrator().run()
for m in hist:
    if m.topic in ("research.result",):
        r = m.payload["result"]; print(f"{m.sender:16s} {r['family']:30s} {r['verdict']}")
    elif m.topic in ("validation.result", "portfolio.proposal", "execution.plan", "report.written", "agent.error"):
        print(f"{m.sender:16s} {m.topic:20s} {str({k: v for k, v in m.payload.items() if k in ('family','validated','strategies','mode','path','error','agent')})[:200]}")
