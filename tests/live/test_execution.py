import datetime as dt
import json

import pytest

from tcn_alpha.backtest.broker import Broker, Fill, Order
from tcn_alpha.config import OandaSettings
from tcn_alpha.live import execution
from tcn_alpha.live.execution import ExecutionError, OandaBroker

UTC = dt.timezone.utc
TOKEN = "SECRET-TOKEN-abc123"
ACCT = "101-001-0000000-001"
BAR = {"ts_close": dt.datetime(2026, 1, 5, 10, 0, tzinfo=UTC)}


class FakeTransport:
    """Scripted responses keyed by (method, path-suffix); the last response of a queue repeats."""

    def __init__(self):
        self.requests: list[dict] = []
        self.routes: dict[tuple[str, str], list] = {}

    def add(self, method, suffix, status=200, payload=None):
        self.routes.setdefault((method, suffix), []).append((status, payload if payload is not None else {}))

    def __call__(self, method, url, headers, body, timeout):
        path = url.split("//", 1)[1].split("/", 1)[1].split("?")[0]
        self.requests.append({"method": method, "url": url, "path": "/" + path, "headers": dict(headers),
                              "json": json.loads(body) if body else None})
        for (m, suffix), q in self.routes.items():
            if m == method and ("/" + path).endswith(suffix):
                status, payload = q.pop(0) if len(q) > 1 else q[0]
                if isinstance(payload, Exception):
                    raise payload
                return status, {}, json.dumps(payload).encode()
        raise AssertionError(f"unscripted request {method} {path}")

    def of(self, method, suffix=""):
        return [r for r in self.requests if r["method"] == method and r["path"].endswith(suffix)]


def make(instrument="EUR_USD", open_trades=None):
    t = FakeTransport()
    t.add("GET", "/summary", payload={"account": {"balance": "1000.00", "NAV": "1005.50", "unrealizedPL": "5.50",
                                                  "openTradeCount": 0, "currency": "USD"},
                                      "lastTransactionID": "100"})
    t.add("GET", "/openTrades", payload={"trades": open_trades or [], "lastTransactionID": "100"})
    sleeps = []
    b = OandaBroker(OandaSettings(token=TOKEN, account_id=ACCT), instrument, transport=t,
                    sleep=sleeps.append, clock=lambda: dt.datetime(2026, 1, 5, 9, 59, tzinfo=UTC))
    b.sleeps = sleeps
    return b, t


def fill_tx(txid, **kw):
    tx = {"id": str(txid), "type": "ORDER_FILL", "time": "1767607200.500000000", "instrument": "EUR_USD",
          "orderID": "7", "reason": "MARKET_ORDER", "commission": "0.0", "price": "1.10002"}
    tx.update(kw)
    return tx


def entry_response(units="1000", price="1.10002", trade="55"):
    return {"orderCreateTransaction": {"id": "101", "time": "1767607199.000000000"},
            "orderFillTransaction": fill_tx(102, units=units, tradeOpened={
                "tradeID": trade, "units": units, "price": price}),
            "lastTransactionID": "102"}


def test_protocol():
    b, _ = make()
    assert isinstance(b, Broker)


def test_market_submit_request_and_fill_via_on_bar():
    b, t = make()
    got = []
    b.on_fill(got.append)
    t.add("POST", "/orders", 201, entry_response())
    o = b.submit(Order(side=1, units=1000, sl=1.0950, tp=1.1100, tag="smc"))
    assert o.id.startswith("tcn-") and o.ts is not None and o.ts.tzinfo is not None
    req = t.of("POST", "/orders")[0]
    order = req["json"]["order"]
    assert req["path"] == f"/v3/accounts/{ACCT}/orders"
    assert order["type"] == "MARKET" and order["units"] == "1000" and order["timeInForce"] == "FOK"
    assert order["positionFill"] == "OPEN_ONLY" and order["instrument"] == "EUR_USD"
    assert order["stopLossOnFill"] == {"price": "1.09500"} and order["takeProfitOnFill"] == {"price": "1.11000"}
    assert order["clientExtensions"] == {"id": o.id, "tag": "smc"}
    h = req["headers"]
    assert h["Authorization"] == f"Bearer {TOKEN}" and h["Accept-Datetime-Format"] == "UNIX"
    assert h["User-Agent"] == "tcn-alpha-live/0.1" and h["Content-Type"] == "application/json"
    assert got == []  # fills are delivered at on_bar only

    t.add("GET", "/transactions/sinceid", payload={
        "transactions": [fill_tx(102, units="1000", commission="0.04", tradeOpened={
            "tradeID": "55", "units": "1000", "price": "1.10002"}, clientOrderID=o.id)],
        "lastTransactionID": "102"})
    fills = b.on_bar(BAR)
    assert len(fills) == 1 and got == fills
    f = fills[0]
    assert isinstance(f, Fill) and f.reason == "entry" and f.side == 1 and f.units == 1000
    assert f.price == 1.10002 and f.commission == pytest.approx(0.04) and f.slippage == 0.0
    assert f.position_id == "55" and f.order_id == o.id and f.bar_ts_close == BAR["ts_close"]
    assert f.ts == dt.datetime.fromtimestamp(1767607200, UTC) + dt.timedelta(milliseconds=500)
    assert t.of("GET", "/transactions/sinceid")[0]["url"].endswith("id=100")
    # next poll starts after the last seen transaction
    b.on_bar({"ts_close": BAR["ts_close"] + dt.timedelta(minutes=5)})
    assert t.of("GET", "/transactions/sinceid")[1]["url"].endswith("id=102")


def test_short_units_sign_and_jpy_precision():
    b, t = make("USD_JPY")
    t.add("POST", "/orders", 201, entry_response(units="-500", price="150.123"))
    b.submit(Order(side=-1, units=500, sl=150.5, tp=149.25))
    o = t.of("POST", "/orders")[0]["json"]["order"]
    assert o["units"] == "-500" and o["instrument"] == "USD_JPY"
    assert o["stopLossOnFill"] == {"price": "150.500"} and o["takeProfitOnFill"] == {"price": "149.250"}


def test_limit_order_pending_blocks_second_entry_and_cancel():
    b, t = make()
    t.add("POST", "/orders", 201, {"orderCreateTransaction": {"id": "201", "time": "1767607199.0"},
                                   "lastTransactionID": "201"})
    o = b.submit(Order(side=1, units=100, type="limit", price=1.09))
    req = t.of("POST", "/orders")[0]["json"]["order"]
    assert req["type"] == "LIMIT" and req["timeInForce"] == "GTC" and req["price"] == "1.09000"
    assert [p.id for p in b.pending_orders()] == [o.id]
    n = len(t.requests)
    with pytest.raises(ExecutionError):
        b.submit(Order(side=1, units=100))
    assert len(t.requests) == n  # refused locally, no HTTP
    t.add("PUT", "/cancel", 200, {"orderCancelTransaction": {"id": "202"}})
    assert b.cancel(o.id) is True
    assert t.of("PUT", "/cancel")[0]["path"].endswith(f"/orders/@{o.id}/cancel")
    assert b.pending_orders() == [] and b.cancel(o.id) is False


def test_cancel_404_returns_false():
    b, t = make()
    t.add("POST", "/orders", 201, {"orderCreateTransaction": {"id": "201", "time": "1767607199.0"}})
    o = b.submit(Order(side=1, units=100, type="stop", price=1.2))
    t.add("PUT", "/cancel", 404, {"errorMessage": "gone"})
    assert b.cancel(o.id) is False


def test_second_entry_refused_when_position_open_no_http():
    b, t = make()
    t.add("POST", "/orders", 201, entry_response())
    b.submit(Order(side=1, units=1000))
    n = len(t.requests)
    with pytest.raises(ExecutionError, match="refused"):
        b.submit(Order(side=-1, units=1000))
    assert len(t.requests) == n


def test_existing_open_trade_at_startup_blocks_entry():
    trade = {"id": "9", "instrument": "EUR_USD", "price": "1.1", "openTime": "1767600000.0",
             "currentUnits": "10", "state": "OPEN"}
    b, t = make(open_trades=[trade])
    with pytest.raises(ExecutionError):
        b.submit(Order(side=1, units=10))
    assert not t.of("POST")


def test_rejections_and_errors():
    b, t = make()
    t.add("POST", "/orders", 201, {"orderCreateTransaction": {"id": "1"},
                                   "orderCancelTransaction": {"reason": "INSUFFICIENT_MARGIN"}})
    with pytest.raises(ExecutionError, match="INSUFFICIENT_MARGIN"):
        b.submit(Order(side=1, units=10))
    t.routes[("POST", "/orders")] = [(400, {"errorMessage": "Invalid value specified for 'order.units'"})]
    with pytest.raises(ExecutionError, match="Invalid value") as ei:
        b.submit(Order(side=1, units=10))
    assert TOKEN not in str(ei.value)
    assert b._pending == {} and b._open == {}  # failures leave no phantom state


def test_post_never_retried_on_5xx():
    b, t = make()
    t.add("POST", "/orders", 503, {"errorMessage": "unavailable"})
    with pytest.raises(ExecutionError, match="outcome unknown"):
        b.submit(Order(side=1, units=10))
    assert len(t.of("POST")) == 1 and b.sleeps == []


def test_post_network_error_not_retried_and_scrubbed():
    b, t = make()
    t.add("POST", "/orders", 200, OSError(f"boom {TOKEN}"))
    with pytest.raises(ExecutionError) as ei:
        b.submit(Order(side=1, units=10))
    assert len(t.of("POST")) == 1 and TOKEN not in str(ei.value)


def test_get_retried_on_503_then_succeeds():
    b, t = make()
    t.routes[("GET", "/summary")] = [(503, {}), (503, {}), (200, {"account": {
        "balance": "10", "NAV": "11", "unrealizedPL": "1", "openTradeCount": 2, "currency": "EUR"}})]
    a = b.account()
    assert len(t.of("GET", "/summary")) == 3 and len(b.sleeps) == 2
    assert (a.balance, a.equity, a.unrealized_pnl, a.open_positions, a.currency) == (10.0, 11.0, 1.0, 2, "EUR")


def test_get_gives_up_after_three_attempts():
    b, t = make()
    t.routes[("GET", "/summary")] = [(503, {"errorMessage": "down"})]
    with pytest.raises(ExecutionError, match="503"):
        b.account()
    assert len(t.of("GET", "/summary")) == 3


def test_positions_mapping_filters_instrument():
    trades = [
        {"id": "55", "instrument": "EUR_USD", "price": "1.10002", "openTime": "1767607200.5", "state": "OPEN",
         "initialUnits": "1000", "currentUnits": "-1000", "stopLossOrder": {"price": "1.10500"},
         "takeProfitOrder": {"price": "1.09000"}, "clientExtensions": {"id": "tcn-x", "tag": "smc"}},
        {"id": "56", "instrument": "GBP_USD", "price": "1.3", "openTime": "1767607200.5", "currentUnits": "5"},
    ]
    b, t = make(open_trades=trades)
    (p,) = b.positions()
    assert (p.id, p.side, p.units, p.entry_price, p.sl, p.tp) == ("55", -1, 1000.0, 1.10002, 1.105, 1.09)
    assert p.order_id == "tcn-x" and p.tag == "smc"
    assert p.entry_ts == dt.datetime.fromtimestamp(1767607200, UTC) + dt.timedelta(milliseconds=500)


def _open_one(b, t):
    t.add("POST", "/orders", 201, entry_response())
    b.submit(Order(side=1, units=1000))


def test_close_position_and_exit_fill():
    b, t = make()
    got = []
    b.on_fill(got.append)
    _open_one(b, t)
    t.add("PUT", "/trades/55/close", 200, {"orderFillTransaction": fill_tx(110, units="-1000")})
    o = b.close_position("55")
    assert t.of("PUT", "/close")[0]["json"] == {"units": "ALL"}
    assert o.close_position_id == "55" and o.side == -1 and o.units == 1000
    t.add("GET", "/transactions/sinceid", payload={"transactions": [
        fill_tx(110, units="-1000", reason="MARKET_ORDER_TRADE_CLOSE", commission="-0.03",
                tradesClosed=[{"tradeID": "55", "units": "-1000", "price": "1.10100", "realizedPL": "0.98"}])]})
    (f,) = b.on_bar(BAR)
    assert (f.reason, f.side, f.units, f.price, f.position_id) == ("close", -1, 1000.0, 1.101, "55")
    assert f.commission == pytest.approx(0.03) and got == [f]
    # position gone locally: a new entry is allowed again
    t.add("POST", "/orders", 201, entry_response(trade="60"))
    b.submit(Order(side=1, units=10))


def test_close_unknown_position_raises():
    b, t = make()
    t.add("GET", "/openTrades", payload={"trades": []})
    with pytest.raises(ExecutionError, match="unknown position"):
        b.close_position("999")


@pytest.mark.parametrize("oanda_reason,ours", [("STOP_LOSS_ORDER", "stop_loss"), ("TAKE_PROFIT_ORDER", "take_profit"),
                                               ("TRAILING_STOP_LOSS_ORDER", "stop_loss")])
def test_sl_tp_fills_mapped(oanda_reason, ours):
    b, t = make()
    _open_one(b, t)
    t.add("GET", "/transactions/sinceid", payload={"transactions": [
        fill_tx(120, units="-1000", reason=oanda_reason, orderID="8",
                tradesClosed=[{"tradeID": "55", "units": "-1000", "price": "1.09500"}])]})
    (f,) = b.on_bar(BAR)
    assert f.reason == ours and f.side == -1 and f.order_id == "8"


def test_other_instrument_fills_ignored_and_pending_fill_clears_pending():
    b, t = make()
    t.add("POST", "/orders", 201, {"orderCreateTransaction": {"id": "201", "time": "1767607199.0"}})
    o = b.submit(Order(side=1, units=100, type="limit", price=1.09))
    t.add("GET", "/transactions/sinceid", payload={"transactions": [
        fill_tx(130, instrument="GBP_USD", units="5", tradeOpened={"tradeID": "1", "units": "5", "price": "1.3"}),
        fill_tx(131, units="100", orderID="201", reason="LIMIT_ORDER", clientOrderID=o.id,
                tradeOpened={"tradeID": "70", "units": "100", "price": "1.09"})]})
    (f,) = b.on_bar(BAR)
    assert f.reason == "entry" and f.position_id == "70"
    assert b.pending_orders() == []
    with pytest.raises(ExecutionError):  # now a position is open
        b.submit(Order(side=1, units=1))


def test_order_cancel_transaction_clears_pending():
    b, t = make()
    t.add("POST", "/orders", 201, {"orderCreateTransaction": {"id": "201", "time": "1767607199.0"}})
    b.submit(Order(side=1, units=100, type="limit", price=1.09))
    t.add("GET", "/transactions/sinceid", payload={"transactions": [
        {"id": "140", "type": "ORDER_CANCEL", "orderID": "201", "reason": "TIME_IN_FORCE_EXPIRED"}]})
    assert b.on_bar(BAR) == [] and b.pending_orders() == []


def test_token_not_in_repr_or_exceptions():
    b, t = make()
    assert TOKEN not in repr(b) and TOKEN not in str(b)
    t.add("POST", "/orders", 401, {"errorMessage": f"Insufficient authorization {TOKEN}"})
    with pytest.raises(ExecutionError) as ei:
        b.submit(Order(side=1, units=10))
    assert TOKEN not in str(ei.value) and TOKEN not in repr(ei.value)


def test_default_transport_uses_certifi_context():
    assert execution._SSL_CONTEXT is not None


# ---- reconciliation (L.3: state drift) --------------------------------------------------------------

def pending_payload(*orders):
    return {"orders": list(orders), "lastTransactionID": "100"}


LIMIT = {"id": "301", "type": "LIMIT", "instrument": "EUR_USD", "units": "-1000", "price": "1.12000",
         "createTime": "1767607000.000000000", "clientExtensions": {"id": "tcn-abc", "tag": "s3"},
         "stopLossOnFill": {"price": "1.12500"}}
TRADE_SL = {"id": "302", "type": "STOP_LOSS", "tradeID": "55", "price": "1.09000"}  # attached to a trade: not an entry
OTHER = dict(LIMIT, id="303", instrument="USD_JPY", clientExtensions={"id": "tcn-jpy"})


def test_reconcile_restores_pending_orders_after_restart():
    b, t = make()
    t.add("GET", "/pendingOrders", payload=pending_payload(LIMIT, TRADE_SL, OTHER))
    rec = b.reconcile()
    assert not rec.ok and rec.venue_only_pending == ("tcn-abc",) and not rec.venue_only_trades
    assert b.pending_orders() == []  # report only, no resync
    b.reconcile(resync=True)
    (o,) = b.pending_orders()
    assert (o.id, o.side, o.units, o.type, o.price, o.sl, o.tag) == ("tcn-abc", -1, 1000.0, "limit", 1.12, 1.125, "s3")
    assert b.reconcile().ok
    with pytest.raises(ExecutionError, match="already exists"):  # the restored pending entry blocks a second entry
        b.submit(Order(side=1, units=1000))


def test_reconcile_detects_manual_close_and_resync_unblocks_entries():
    b, t = make()
    t.add("GET", "/pendingOrders", payload=pending_payload())
    t.add("POST", "/orders", status=201, payload=entry_response())
    b.submit(Order(side=1, units=1000, sl=1.09, tp=1.11))
    rec = b.reconcile()  # venue openTrades still empty: the trade was closed outside this process
    assert rec.local_only_trades == ("55",) and not rec.ok
    b.reconcile(resync=True)
    assert b.reconcile().ok
    t.add("POST", "/orders", status=201, payload=entry_response(trade="56"))
    b.submit(Order(side=1, units=1000))  # no longer refused


def test_reconcile_flags_unit_mismatch():
    venue = [{"id": "55", "instrument": "EUR_USD", "currentUnits": "1000", "price": "1.10000",
              "openTime": "1767607000.000000000", "clientExtensions": {"id": "tcn-1"}}]
    b, t = make(open_trades=venue)
    t.add("GET", "/pendingOrders", payload=pending_payload())
    b._ensure_init()
    b._open["55"] = (1, 600.0)  # e.g. a partial close the process missed
    rec = b.reconcile()
    assert rec.unit_mismatches == ("55",) and not rec.ok
