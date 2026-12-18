"""Live OANDA v20 implementation of the `Broker` Protocol (L.2).

Docs relied on (https://developer.oanda.com/rest-live-v20/):
- order-ep:       POST /v3/accounts/{id}/orders (201: orderCreateTransaction always; orderFillTransaction /
                  orderCancelTransaction only if filled / cancelled immediately; 400: orderRejectTransaction +
                  errorMessage), PUT .../orders/{orderSpecifier}/cancel (specifier = order id or "@<clientID>").
- order-df:       positionFill OPEN_ONLY = "only allow Positions to be opened or extended" (never reduces/closes).
- transaction-df: OrderFillTransaction (orderID, clientOrderID, instrument, units, reason, commission,
                  tradeOpened, tradesClosed, tradeReduced), OrderFillReason, OrderCancelTransaction.reason.
- transaction-ep: GET .../transactions/sinceid?id=N -> {transactions, lastTransactionID}.
- trade-ep:       GET .../openTrades, PUT .../trades/{tradeID}/close {"units": "ALL"}.
- account-ep:     GET .../summary -> account{balance, NAV, unrealizedPL, openTradeCount, currency}.
NOT confirmed from the docs fetched (verify in the practice smoke test): the `tradeClientExtensions` order
field name, ClientExtensions id/tag length limits, ordering of sinceid results (we sort by id ourselves),
and the per-trade `price` inside tradeOpened/tradesClosed (we fall back to the deprecated top-level `price`).

Semantics and deliberate deviations from SimBroker
- ONE instrument per broker instance.
- US account (FIFO, no hedging): `submit` REFUSES (ExecutionError) any entry while this instrument has an open
  trade or a pending entry order. The check uses local state seeded from OANDA on first use and kept current
  by `on_bar`; it makes no HTTP request once initialised. Stale state errs on the side of refusing.
- Fills are delivered ONLY from `on_bar` (poll of transactions/sinceid), never from `submit`, even for market
  orders that OANDA fills instantly. Live fills that occur between bars are therefore delivered at the next
  `on_bar`; `Fill.ts` is the OANDA transaction time, `bar_ts_close` is the bar passed to that `on_bar`.
- slippage is reported as 0.0 (unknown live; measured separately in L.3). `price` is the true executed price.
- POST/PUT are NEVER retried (a retry could double-fill); a 5xx / network failure on them raises
  ExecutionError whose text says the outcome is unknown. Idempotent GETs retry up to 3 attempts.
- The token is only ever placed in the Authorization header; exception texts are scrubbed of it.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from tcn_alpha.backtest.broker import Account, Fill, FillCallback, Order, Position
from tcn_alpha.config import OandaSettings
from tcn_alpha.data.oanda import _SSL_CONTEXT

UTC = dt.timezone.utc
USER_AGENT = "tcn-alpha-live/0.1"
RETRY_STATUSES = {429, 500, 502, 503, 504}
GET_ATTEMPTS = 3

# transport(method, url, headers, body, timeout) -> (status, response headers, body)
Transport = Callable[[str, str, Mapping[str, str], "bytes | None", float], "tuple[int, Mapping[str, str], bytes]"]


class ExecutionError(RuntimeError):
    """Order refused, rejected, or the venue could not be reached. Never contains credentials."""


def urllib_transport(method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float):
    req = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CONTEXT) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()


def parse_unix(s: str) -> dt.datetime:
    """OANDA `Accept-Datetime-Format: UNIX` time: "1700000000.123456789" -> tz-aware UTC (microseconds)."""
    sec, _, frac = str(s).partition(".")
    return dt.datetime.fromtimestamp(int(sec), UTC) + dt.timedelta(microseconds=int((frac + "000000")[:6]))


def _sign(x: float) -> int:
    return 1 if x > 0 else -1


def _exit_reason(oanda_reason: str) -> str:
    if oanda_reason in ("STOP_LOSS_ORDER", "TRAILING_STOP_LOSS_ORDER", "GUARANTEED_STOP_LOSS_ORDER"):
        return "stop_loss"
    if oanda_reason == "TAKE_PROFIT_ORDER":
        return "take_profit"
    return "close"  # MARKET_ORDER_TRADE_CLOSE, closeouts, anything else that reduces a trade


@dataclass(frozen=True)
class Reconciliation:
    """Local vs venue state for one instrument. `ok` only if identical."""

    local_only_trades: tuple[str, ...] = ()
    venue_only_trades: tuple[str, ...] = ()
    unit_mismatches: tuple[str, ...] = ()
    local_only_pending: tuple[str, ...] = ()
    venue_only_pending: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.local_only_trades or self.venue_only_trades or self.unit_mismatches
                    or self.local_only_pending or self.venue_only_pending)


class OandaBroker:
    def __init__(
        self,
        settings: OandaSettings,
        instrument: str = "EUR_USD",
        *,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(UTC),
        timeout: float = 15.0,
        precision: int | None = None,
    ) -> None:
        self._token = settings.token
        self._account_id = settings.account_id
        self._base_url = settings.base_url.rstrip("/")
        self._env = settings.env
        self.instrument = instrument
        self._precision = precision if precision is not None else (3 if instrument.endswith("JPY") else 5)
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._timeout = timeout
        self._lock = threading.RLock()
        self._cb: list[FillCallback] = []
        self._init_done = False
        self._last_tx = 0
        self._open: dict[str, tuple[int, float]] = {}  # tradeID -> (side, units)
        self._pending: dict[str, Order] = {}  # our order id -> Order (limit/stop entries awaiting fill)
        self._oanda_order: dict[str, str] = {}  # our order id -> OANDA order id

    def __repr__(self) -> str:
        return f"OandaBroker(instrument={self.instrument!r}, env={self._env!r})"

    # ---- HTTP ---------------------------------------------------------------------------------------
    def _scrub(self, text: str) -> str:
        return text.replace(self._token, "***") if self._token else text

    def _fail(self, msg: str) -> ExecutionError:
        return ExecutionError(self._scrub(msg))

    def _acct(self, suffix: str) -> str:
        return f"/v3/accounts/{urllib.parse.quote(self._account_id, safe='')}{suffix}"

    def _request(self, method: str, path: str, body: dict | None = None, *, query: dict | None = None,
                 ok_statuses: tuple[int, ...] = ()) -> tuple[int, dict]:
        url = self._base_url + path + ("?" + urllib.parse.urlencode(query) if query else "")
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept-Datetime-Format": "UNIX",
            "User-Agent": USER_AGENT,
        }
        data = json.dumps(body).encode() if body is not None else None
        idempotent = method == "GET"
        attempts = GET_ATTEMPTS if idempotent else 1
        what = f"{method} {path}"
        for attempt in range(1, attempts + 1):
            try:
                status, _, raw = self._transport(method, url, headers, data, self._timeout)
            except Exception as e:  # network / TLS / timeout
                if attempt < attempts:
                    self._sleep(0.5 * attempt)
                    continue
                tail = "" if idempotent else " (outcome unknown: check positions() before retrying)"
                raise self._fail(f"{what}: transport error {type(e).__name__}: {e}{tail}") from None
            if status in RETRY_STATUSES and idempotent and attempt < attempts:
                self._sleep(0.5 * attempt)
                continue
            break
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        if 200 <= status < 300 or status in ok_statuses:
            return status, payload
        msg = payload.get("errorMessage") or (payload.get("orderRejectTransaction") or {}).get("rejectReason") \
            or raw[:200].decode("utf-8", "replace")
        tail = " (outcome unknown: check positions() before retrying)" if status >= 500 and not idempotent else ""
        raise self._fail(f"{what} -> HTTP {status}: {msg}{tail}")

    # ---- helpers ------------------------------------------------------------------------------------
    def _px(self, price: float) -> str:
        return f"{price:.{self._precision}f}"

    def _ensure_init(self) -> None:
        with self._lock:
            if self._init_done:
                return
            _, summ = self._request("GET", self._acct("/summary"))
            last = int(summ.get("lastTransactionID") or (summ.get("account") or {}).get("lastTransactionID") or 0)
            self._open = {p.id: (p.side, p.units) for p in self._fetch_positions()}
            self._last_tx = last
            self._init_done = True

    def _fetch_pending(self) -> list[Order]:
        """Pending ENTRY orders at OANDA for this instrument (trade-attached SL/TP orders are excluded)."""
        _, data = self._request("GET", self._acct("/pendingOrders"))
        out = []
        for o in data.get("orders", []):
            if o.get("instrument") != self.instrument or o.get("type") not in ("LIMIT", "STOP", "MARKET_IF_TOUCHED"):
                continue
            ext = o.get("clientExtensions") or {}
            units = float(o["units"])
            sl = (o.get("stopLossOnFill") or {}).get("price")
            tp = (o.get("takeProfitOnFill") or {}).get("price")
            out.append(Order(side=_sign(units), units=abs(units), type="limit" if o["type"] == "LIMIT" else "stop",
                             price=float(o["price"]), sl=float(sl) if sl is not None else None,
                             tp=float(tp) if tp is not None else None, tag=str(ext.get("tag", "")),
                             id=str(ext.get("id") or o["id"]), ts=parse_unix(o["createTime"]) if o.get("createTime") else None))
        return out

    def reconcile(self, resync: bool = False) -> "Reconciliation":
        """Compare local state with OANDA. Differences mean something happened outside this process
        (manual close in the UI, a restart, an order whose response was lost). With resync=True the
        venue's state is adopted (call at startup: restores pending orders after a restart)."""
        self._ensure_init()
        venue_trades = {p.id: (p.side, p.units) for p in self._fetch_positions()}
        venue_pending = {o.id: o for o in self._fetch_pending()}
        with self._lock:
            local_trades, local_pending = dict(self._open), dict(self._pending)
            rec = Reconciliation(
                local_only_trades=tuple(sorted(set(local_trades) - set(venue_trades))),
                venue_only_trades=tuple(sorted(set(venue_trades) - set(local_trades))),
                unit_mismatches=tuple(sorted(t for t in set(local_trades) & set(venue_trades) if local_trades[t] != venue_trades[t])),
                local_only_pending=tuple(sorted(set(local_pending) - set(venue_pending))),
                venue_only_pending=tuple(sorted(set(venue_pending) - set(local_pending))),
            )
            if resync:
                self._open = venue_trades
                self._pending = {oid: local_pending.get(oid, o) for oid, o in venue_pending.items()}
        return rec

    def _fetch_positions(self) -> list[Position]:
        _, data = self._request("GET", self._acct("/openTrades"))
        out = []
        for t in data.get("trades", []):
            if t.get("instrument") != self.instrument:
                continue
            units = float(t["currentUnits"])
            ext = t.get("clientExtensions") or {}
            sl = (t.get("stopLossOrder") or {}).get("price")
            tp = (t.get("takeProfitOrder") or {}).get("price")
            out.append(Position(
                id=str(t["id"]), order_id=str(ext.get("id", "")), side=_sign(units), units=abs(units),
                entry_price=float(t["price"]), entry_ts=parse_unix(t["openTime"]),
                sl=float(sl) if sl is not None else None, tp=float(tp) if tp is not None else None,
                tag=str(ext.get("tag", "")),
            ))
        return out

    # ---- Broker interface ---------------------------------------------------------------------------
    def submit(self, order: Order) -> Order:
        order.validate()
        self._ensure_init()
        if order.close_position_id is not None:
            return self._close_trade(order.close_position_id)
        with self._lock:
            if self._open or self._pending:
                raise ExecutionError(
                    f"refused entry on {self.instrument}: a position or pending entry already exists "
                    "(US account: FIFO, no hedging)")
            units = round(order.units)
            if units < 1 or abs(units - order.units) > 1e-6:
                raise ExecutionError(f"units must be a whole number >= 1, got {order.units}")
            oid = f"tcn-{uuid.uuid4().hex[:16]}"
            ext = {"id": oid, "tag": order.tag[:128]}
            body: dict = {
                "type": order.type.upper(),
                "instrument": self.instrument,
                "units": str(order.side * units),
                "positionFill": "OPEN_ONLY",  # order-df: can only open/extend, never reduce or close
                "clientExtensions": ext,
                "tradeClientExtensions": dict(ext),  # so openTrades carries our id/tag (unconfirmed name)
            }
            if order.type == "market":
                body["timeInForce"] = "FOK"
            else:
                body["timeInForce"] = "GTC"
                body["price"] = self._px(order.price)
            if order.sl is not None:
                body["stopLossOnFill"] = {"price": self._px(order.sl)}
            if order.tp is not None:
                body["takeProfitOnFill"] = {"price": self._px(order.tp)}
            _, resp = self._request("POST", self._acct("/orders"), {"order": body})
            fill = resp.get("orderFillTransaction")
            cancel = resp.get("orderCancelTransaction")
            create = resp.get("orderCreateTransaction") or {}
            if cancel and not fill:
                raise ExecutionError(f"order cancelled by OANDA: {cancel.get('reason', 'unknown reason')}")
            if resp.get("orderRejectTransaction"):
                raise ExecutionError(
                    f"order rejected by OANDA: {resp['orderRejectTransaction'].get('rejectReason', 'unknown')}")
            ts = parse_unix((fill or create).get("time")) if (fill or create).get("time") else self._clock()
            placed = replace(order, id=oid, ts=ts)
            if fill:
                opened = fill.get("tradeOpened")
                if not opened:
                    raise ExecutionError("market order filled without opening a trade; check the account")
                self._open[str(opened["tradeID"])] = (order.side, float(units))
            elif order.type == "market":
                raise ExecutionError("market order neither filled nor cancelled; check positions()")
            else:
                self._pending[oid] = placed
                self._oanda_order[oid] = str(create.get("id", ""))
            return placed

    def _close_trade(self, trade_id: str) -> Order:
        with self._lock:
            side_units = self._open.get(trade_id)
            if side_units is None:
                self._open = {p.id: (p.side, p.units) for p in self._fetch_positions()}
                side_units = self._open.get(trade_id)
            if side_units is None:
                raise ExecutionError(f"unknown position {trade_id}")
            path = self._acct(f"/trades/{urllib.parse.quote(trade_id, safe='')}/close")
            _, resp = self._request("PUT", path, {"units": "ALL"})
            ts = resp.get("orderFillTransaction", {}).get("time")
            return Order(side=-side_units[0], units=side_units[1], close_position_id=trade_id,
                         id=f"tcn-close-{uuid.uuid4().hex[:12]}", ts=parse_unix(ts) if ts else self._clock())

    def close_position(self, position_id: str) -> Order:
        self._ensure_init()
        return self._close_trade(position_id)

    def cancel(self, order_id: str) -> bool:
        with self._lock:
            if order_id not in self._pending:
                return False
            path = self._acct(f"/orders/@{urllib.parse.quote(order_id, safe='')}/cancel")
            status, _ = self._request("PUT", path, ok_statuses=(404,))
            self._pending.pop(order_id, None)
            self._oanda_order.pop(order_id, None)
            return status != 404  # 404: already filled or gone

    def pending_orders(self) -> list[Order]:
        with self._lock:
            return list(self._pending.values())

    def positions(self) -> list[Position]:
        return self._fetch_positions()

    def account(self) -> Account:
        _, data = self._request("GET", self._acct("/summary"))
        a = data.get("account", {})
        return Account(
            balance=float(a["balance"]), equity=float(a["NAV"]), unrealized_pnl=float(a.get("unrealizedPL", 0)),
            open_positions=int(a.get("openTradeCount", 0)), currency=a.get("currency", "USD"))

    def on_fill(self, callback: FillCallback) -> None:
        self._cb.append(callback)

    def on_bar(self, bar: Mapping) -> list[Fill]:
        self._ensure_init()
        bar_close = bar["ts_close"]
        with self._lock:
            _, data = self._request("GET", self._acct("/transactions/sinceid"), query={"id": self._last_tx})
            txs = sorted(data.get("transactions", []), key=lambda t: int(t["id"]))
            fills: list[Fill] = []
            for tx in txs:
                kind = tx.get("type")
                if kind == "ORDER_FILL" and tx.get("instrument") == self.instrument:
                    fills.extend(self._convert_fill(tx, bar_close))
                elif kind == "ORDER_CANCEL":
                    self._forget_pending(str(tx.get("orderID", "")), tx.get("clientOrderID"))
            seen = max([int(t["id"]) for t in txs], default=self._last_tx)
            self._last_tx = max(self._last_tx, seen, int(data.get("lastTransactionID") or 0))
        for f in fills:
            for cb in self._cb:
                cb(f)
        return fills

    # ---- transaction -> Fill ------------------------------------------------------------------------
    def _forget_pending(self, oanda_id: str, client_id: str | None) -> None:
        for oid in [k for k, v in self._oanda_order.items() if v == oanda_id or k == client_id]:
            self._pending.pop(oid, None)
            self._oanda_order.pop(oid, None)

    def _convert_fill(self, tx: dict, bar_close: dt.datetime) -> list[Fill]:
        txid = str(tx["id"])
        ts = parse_unix(tx["time"])
        reason = str(tx.get("reason", ""))
        order_ref = str(tx.get("clientOrderID") or tx.get("orderID") or "")
        commission = abs(float(tx.get("commission") or 0.0))
        parts: list[tuple[str, dict, str, str]] = []  # (trade id, record, our reason, kind)
        opened = tx.get("tradeOpened")
        if opened:
            parts.append((str(opened["tradeID"]), opened, "entry", "opened"))
        for key in ("tradesClosed", "tradeReduced"):
            recs = tx.get(key) or []
            for rec in recs if isinstance(recs, list) else [recs]:
                parts.append((str(rec["tradeID"]), rec, _exit_reason(reason), key))
        total_units = sum(abs(float(r["units"])) for _, r, _, _ in parts) or 1.0
        out = []
        for i, (trade_id, rec, our_reason, kind) in enumerate(parts):
            units = float(rec["units"])
            price = float(rec.get("price") or tx["price"])
            out.append(Fill(
                id=f"F{txid}" if len(parts) == 1 else f"F{txid}.{i}",
                order_id=order_ref, position_id=trade_id, ts=ts, bar_ts_close=bar_close,
                side=_sign(units), units=abs(units), price=price, reason=our_reason,  # type: ignore[arg-type]
                slippage=0.0, commission=commission * abs(units) / total_units))
            if our_reason == "entry":
                self._open[trade_id] = (_sign(units), abs(units))
                self._forget_pending(str(tx.get("orderID", "")), tx.get("clientOrderID"))
            else:
                side, held = self._open.get(trade_id, (-_sign(units), abs(units)))
                left = held - abs(units)
                if kind == "tradesClosed" or left <= 1e-9:
                    self._open.pop(trade_id, None)
                else:
                    self._open[trade_id] = (side, left)
        return out
