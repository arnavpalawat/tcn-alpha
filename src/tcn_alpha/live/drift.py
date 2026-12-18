"""L.3 live-vs-backtest drift: fill quality, signal agreement and broker state, as one daily report.

Fills: `TrackedBroker` wraps any `Broker` (it is one itself, so strategy code is unchanged). On submit it captures
the reference price the backtest would assume -- the executable quote (buy: ask, sell: bid) for market orders and
closes, the order price for limit/stop entries, the SL/TP level for stop-loss/take-profit exits -- and on each
fill measures adverse slippage in pips: side * (fill - reference) / pip (positive = worse than reference). The
cost model's assumption for the same fill (`CostModel.slippage`, documented there as uncalibrated ASSUMPTIONS) is
recorded alongside. Market and stop fills feed `RiskManager.record_slippage`, i.e. the Q4 divergence kill rule.

Report: `daily_report(...)` combines fill stats, the signal-agreement result (live/agreement.py: live bars and
events vs the day rebuilt from re-downloaded history) and `OandaBroker.reconcile()` (local vs venue state). It is
written under data_dir()/drift/<INSTRUMENT>/<YYYY-MM-DD>/ -- never into git, it holds account activity.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from tcn_alpha.backtest.broker import Fill, FillCallback, Order
from tcn_alpha.data import qa

EXIT_KIND = {"stop_loss": "stop", "take_profit": "limit", "close": "market", "end_of_data": "market"}


@dataclass(frozen=True)
class FillRecord:
    fill_id: str
    ts: dt.datetime
    order_id: str
    position_id: str
    reason: str
    kind: str  # cost-model kind: market | stop | limit
    side: int
    units: float
    reference: float | None  # price the backtest would assume; None if unknown (fill not tracked from submit)
    price: float
    adverse_pips: float | None
    assumed_pips: float


class TrackedBroker:
    """A Broker that records the reference price of every order and the slippage of every fill."""

    def __init__(self, broker, instrument: str, quote: Callable[[], object | None], costs, risk=None) -> None:
        self.broker, self.instrument, self.quote, self.costs, self.risk = broker, instrument, quote, costs, risk
        self.pip = qa.pip_size(instrument)
        self.records: list[FillRecord] = []
        self._ref: dict[str, tuple[float | None, str]] = {}  # order id -> (reference price, kind)
        self._levels: dict[str, tuple[float | None, float | None]] = {}  # order id / position id -> (sl, tp)

    # ---- delegated Broker surface --------------------------------------------------------------------
    def cancel(self, order_id: str) -> bool:
        return self.broker.cancel(order_id)

    def pending_orders(self):
        return self.broker.pending_orders()

    def positions(self):
        return self.broker.positions()

    def account(self):
        return self.broker.account()

    def on_fill(self, callback: FillCallback) -> None:
        self.broker.on_fill(callback)

    # ---- tracked calls -------------------------------------------------------------------------------
    def _executable(self, side: int) -> float | None:
        q = self.quote()
        if q is None:
            return None
        return q.ask if side > 0 else q.bid

    def submit(self, order: Order) -> Order:
        if order.close_position_id:
            return self.close_position(order.close_position_id)
        ref = self._executable(order.side) if order.type == "market" else order.price
        placed = self.broker.submit(order)
        self._ref[placed.id] = (ref, order.type)
        self._levels[placed.id] = (order.sl, order.tp)
        return placed

    def close_position(self, position_id: str) -> Order:
        pos = next((p for p in self.broker.positions() if p.id == position_id), None)
        ref = self._executable(-pos.side) if pos is not None else None
        placed = self.broker.close_position(position_id)
        self._ref[placed.id] = (ref, "market")
        return placed

    def on_bar(self, bar: Mapping) -> list[Fill]:
        fills = self.broker.on_bar(bar)
        for f in fills:
            self._record(f)
        return fills

    def _record(self, f: Fill) -> None:
        if f.reason == "entry":
            ref, kind = self._ref.get(f.order_id, (None, "market"))
            self._levels[f.position_id] = self._levels.get(f.order_id, (None, None))
        elif f.reason in ("stop_loss", "take_profit"):
            sl, tp = self._levels.get(f.position_id, (None, None))
            ref, kind = (sl if f.reason == "stop_loss" else tp), EXIT_KIND[f.reason]
        else:
            ref, kind = self._ref.get(f.order_id, (None, EXIT_KIND.get(f.reason, "market")))
        kind = {"limit": "limit", "stop": "stop"}.get(kind, "market")
        adverse = None if ref is None else f.side * (f.price - ref) / self.pip
        assumed = self.costs.slippage(f.ts, f.side, kind) / self.pip
        rec = FillRecord(f.id, f.ts, f.order_id, f.position_id, f.reason, kind, f.side, f.units, ref, f.price,
                         None if adverse is None else round(adverse, 4), round(assumed, 4))
        self.records.append(rec)
        if self.risk is not None and adverse is not None and kind != "limit":
            self.risk.record_slippage(adverse)


def fill_stats(records: list[FillRecord]) -> dict:
    """Per cost-model kind: count, mean/p90 adverse pips, mean assumed pips, ratio (None when not measurable)."""
    out = {}
    for kind in ("market", "stop", "limit"):
        rs = [r for r in records if r.kind == kind and r.adverse_pips is not None]
        if not rs:
            continue
        adv = sorted(r.adverse_pips for r in rs)
        mean_adv = sum(adv) / len(adv)
        mean_ass = sum(r.assumed_pips for r in rs) / len(rs)
        out[kind] = {"n": len(rs), "mean_adverse_pips": round(mean_adv, 3),
                     "p90_adverse_pips": adv[min(len(adv) - 1, int(0.9 * len(adv)))],
                     "mean_assumed_pips": round(mean_ass, 3),
                     "ratio": round(mean_adv / mean_ass, 2) if mean_ass > 0 else None}
    out["untracked"] = sum(1 for r in records if r.adverse_pips is None)
    return out


def _jsonable(x):
    if dataclasses.is_dataclass(x):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (dt.datetime, dt.date)):
        return x.isoformat()
    return x


def daily_report(instrument: str, day: dt.date, records: list[FillRecord], agreement: Mapping | None = None,
                 reconciliation=None, risk=None) -> dict:
    """Everything the drift report shows, as plain data. `ok` is False if any part shows drift."""
    stats = fill_stats(records)
    slip_bad = [k for k, v in stats.items() if isinstance(v, dict) and v.get("ratio") is not None and v["ratio"] > 2.0]
    agree_ok = None if agreement is None else all(getattr(r, "ok", False) for r in agreement.values())
    rec_ok = None if reconciliation is None else reconciliation.ok
    killed = None if risk is None else risk.killed
    ok = not slip_bad and agree_ok is not False and rec_ok is not False and not killed
    return {"instrument": instrument, "day": day, "ok": ok, "fills": stats, "slippage_over_2x": slip_bad,
            "agreement_ok": agree_ok, "agreement": agreement or {}, "reconciliation_ok": rec_ok,
            "reconciliation": reconciliation, "risk_killed": killed,
            "risk_drawdown": None if risk is None else round(risk.drawdown, 4)}


def render_markdown(rep: Mapping) -> str:
    flag = lambda v: "n/a" if v is None else ("OK" if v else "DRIFT")  # noqa: E731
    lines = [f"# Drift report — {rep['instrument']} {rep['day']}", "",
             f"**Overall: {'OK' if rep['ok'] else 'DRIFT — investigate before trading'}**", "",
             "| check | status |", "|---|---|",
             f"| fill slippage vs cost-model assumption (<= 2x) | {flag(not rep['slippage_over_2x'])} |",
             f"| signal agreement (live vs re-downloaded history) | {flag(rep['agreement_ok'])} |",
             f"| broker state vs OANDA (reconcile) | {flag(rep['reconciliation_ok'])} |",
             f"| risk kill switch | {'KILLED: ' + rep['risk_killed'] if rep['risk_killed'] else 'armed'} |", "",
             "## Fills (adverse pips; positive = worse than the reference price)", "",
             "| kind | n | mean | p90 | assumed | ratio |", "|---|---|---|---|---|---|"]
    for kind, v in rep["fills"].items():
        if isinstance(v, dict):
            lines.append(f"| {kind} | {v['n']} | {v['mean_adverse_pips']} | {v['p90_adverse_pips']} | {v['mean_assumed_pips']} | {v['ratio']} |")
    lines.append(f"\nFills without a tracked reference price: {rep['fills'].get('untracked', 0)}")
    if rep["reconciliation"] is not None and not rep["reconciliation_ok"]:
        lines += ["", "## Broker state differences", "", f"`{_jsonable(rep['reconciliation'])}`"]
    if rep["agreement"]:
        lines += ["", "## Signal agreement by timeframe", ""]
        lines += [f"- {tf}: {'OK' if getattr(r, 'ok', False) else 'DRIFT'}" for tf, r in rep["agreement"].items()]
    return "\n".join(lines) + "\n"


def write_report(root: Path, rep: Mapping, records: list[FillRecord]) -> Path:
    """data_dir()/drift/<INST>/<day>/report.{md,json} + fills.parquet (atomic writes; rerunning a day overwrites)."""
    out = root / "drift" / rep["instrument"] / str(rep["day"])
    out.mkdir(parents=True, exist_ok=True)

    def atomic(name: str, data: bytes) -> None:
        tmp = out / (name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, out / name)

    atomic("report.json", json.dumps(_jsonable(rep), indent=1, default=str).encode())
    atomic("report.md", render_markdown(rep).encode())
    if records:
        tmp = out / "fills.parquet.tmp"
        pl.DataFrame([dataclasses.asdict(r) for r in records]).write_parquet(tmp)
        os.replace(tmp, out / "fills.parquet")
    return out
