"""Where the raw data lives. Override with environment variables; defaults are relative to this folder:
  QL_TRADE_DATA  raw NSE minute data / F&O bhavcopies   (default ../../Trade/data)
  QL_SBAT        the SBAT app folder (history, seed data) (default ../../AILearning/sbat)"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
TRADE = os.environ.get("QL_TRADE_DATA") or os.path.normpath(os.path.join(_HERE, "..", "..", "Trade", "data")).replace("\\", "/")
SBAT = os.environ.get("QL_SBAT") or os.path.normpath(os.path.join(_HERE, "..", "..", "AILearning", "sbat")).replace("\\", "/")
