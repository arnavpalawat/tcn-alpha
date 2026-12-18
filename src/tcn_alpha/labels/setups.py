"""P2.3 setup generator S0 -> S4 (docs/smc-spec.md §5) plus named-composite evaluation slices.

Long side described; short is the exact mirror. Every stage is stamped at its own `known_at` and the candidate
is emitted at S4.known_at (the decision bar close). Nothing after that bar is read (truncation test).

  S0  HTF structure state == bull (feature `htf_{htf}_{htf_scale}_state`, completed HTF bars only), read at S1.
      s0_at = the bar at which that state last changed to bull.
      `require_htf=False` (pre-registered wider variants, d-0c31) skips S0: no HTF bias is required, so both
      directions may qualify subject to the other stages. s0_at is then only the bar of the last HTF state change
      (whatever the state), and the HTF feature column is not needed.
  S1  SSL breach (the sweep detector's `sweep_breach` event, at the breach bar). d-87cd: the resolved class
      (wick_sweep / failed_breakout / held) is a delayed target and is NEVER read; `s1_close_back=True` instead
      requires the breach bar itself to have closed back above the level (known at the breach bar).
      Level-group split / significance filter (integrator note m-5e39): `s1_groups`, `s1_swing_scales`,
      `s1_min_pen_atr`. Placebo levels never qualify.
  S2  structure event on `scale`: CHoCH_bull, or BOS_bull with displacement (`disp_aligned`), 1..W1 bars after S1.
      The latest pending S1 is the parent; every pending S1 of that side is consumed.
  S3  zone from the S2 impulse, resolved `s3_wait_bars` after S2 (an FVG is known one bar after its middle
      candle): the OB whose break is the S2 event (d-9892) and/or the latest bull FVG whose middle candle lies in
      (S1, S2] and is not yet filled. Both and overlapping -> "ob+fvg" with the intersection as zone (the unicorn
      proxy; breakers were dropped, d-309d). Both but disjoint -> `zone_pref`.
      `s3_event_id` is the OB id, the FVG id, or "<ob id>|<fvg id>" for "ob+fvg".
  S4  within W2 bars of S3 (strictly after it): the bar's executable-side wick enters the zone (long: ask_l <=
      top, d-e3d1), its mid close has not gone through the far edge (d-0702), the close is inside an allowed
      killzone (d-c493), not in a news blackout, not in rollover. A touch outside those windows does not consume
      the setup; it keeps waiting until W2.
  SL  beyond the S1 sweep extreme (lowest mid low S1..S2) and/or the zone far edge (`sl_mode`), minus a buffer.
  TP  nearest opposing registry/EQ level that is unswept at S4 and known at S4 (`tp_groups`).
  News gate: `block_news=True` requires a news calendar (ValueError otherwise; no silent "no blackout").
  entry_ref = mid close at S4 (geometry on mid; executable prices belong to the label step, d-e3d1).

Warm-up: rows whose S4 falls inside the first `warmup_days` of the input are flagged `warmup` (HTF features need
months of history). `drop_warmup=True` removes them instead.
Slices are EVALUATION ONLY, never features. They are pure functions of information known at S4.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from tcn_alpha.smc.core import run_detector
from tcn_alpha.smc.htf import htf_bounds
from tcn_alpha.smc.sessions import SessionFeatures
from tcn_alpha.smc.suite import DETECTORS, SuiteResult, run_suite

NY = ZoneInfo("America/New_York")
UTC_US = pl.Datetime("us", "UTC")
KZ_NAMES = ("asia", "london", "ny_am", "london_close", "ny_pm")
DROP_REASONS = ("sl_wrong_side", "tp_no_level", "rr_nonpositive", "rr_below_min")


@dataclass(frozen=True)
class SetupParams:
    """Every field is a tunable trial parameter; `as_dict()` is JSON-safe and feeds `log_trial(params=...)`."""

    scale: str = "int"  # structure scale for S2 (and the OB scale; suite OB runs on "int")
    W1: int = 12  # S2 within W1 entry-TF bars of S1
    W2: int = 24  # S4 within W2 bars of S3
    s3_wait_bars: int = 1  # bars after S2 before the zone is fixed (late FVG completion)
    htf: str = "H1"
    htf_scale: str = "int"
    require_htf: bool = True  # False skips S0 (no HTF bias filter); True = behaviour as before
    s1_groups: tuple[str, ...] | None = None  # None = every non-placebo group
    s1_swing_scales: tuple[str, ...] = ("ext",)  # swing-group sweeps: only these swing scales qualify
    s1_min_pen_atr: float = 0.0  # significance: penetration (ATR[t-1] units) at the breach bar
    s1_close_back: bool = False  # require the breach bar to close back inside (known at the breach bar)
    allow_bos: bool = True  # S2 may be BOS with displacement as well as CHoCH
    use_ob: bool = True
    use_fvg: bool = True
    zone_pref: str = "ob"  # when OB and FVG are both present but disjoint
    killzones: tuple[str, ...] = ("london", "ny_am", "london_close", "ny_pm")
    block_news: bool = True
    block_rollover: bool = True
    sl_mode: str = "widest"  # "sweep" | "zone" | "widest"
    sl_buffer_pips: float = 1.0
    tp_groups: tuple[str, ...] | None = None  # None = every non-placebo group
    min_rr: float = 0.0
    warmup_days: float = 90.0
    drop_warmup: bool = False
    crt_htf: str = "H1"  # HTF whose candles define the CRT slice
    pip: float = 0.0001

    def __post_init__(self) -> None:
        if self.W1 < 1 or self.W2 < 1 or self.s3_wait_bars < 0:
            raise ValueError("W1, W2 >= 1 and s3_wait_bars >= 0")
        if self.sl_mode not in ("sweep", "zone", "widest") or self.zone_pref not in ("ob", "fvg"):
            raise ValueError("bad sl_mode / zone_pref")
        if not (self.use_ob or self.use_fvg):
            raise ValueError("need use_ob or use_fvg")
        bad = set(self.killzones) - set(KZ_NAMES)
        if bad or self.scale not in ("int", "ext"):
            raise ValueError(f"bad killzones {bad} or scale {self.scale!r}")

    def as_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    def trial_key(self) -> str:
        d = self.as_dict()
        if d["require_htf"]:  # default omitted so keys of pre-existing (HTF-on) trials stay identical
            del d["require_htf"]
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class SetupResult:
    candidates: pl.DataFrame
    drops: Counter  # sl/tp invalid candidates, by reason (DROP_REASONS)
    funnel: Counter  # stage pass/fail counts, incl. `s1:{group}` and `s1_rejected:{why}`
    params: SetupParams

    def __post_init__(self) -> None:
        self.drops, self.funnel = Counter(self.drops), Counter(self.funnel)


def run_inputs(bars: pl.DataFrame, tf: str, news_events: pl.DataFrame | None = None) -> SuiteResult:
    """Run all 11 detectors (sessions with the optional point-in-time news calendar). One code path with live."""
    names = [n for n in DETECTORS if n != "sessions"]
    res = run_suite(bars, tf, names)
    sess = run_detector(SessionFeatures(tf, news_events), bars)
    feats = res.features.join(sess.features, on="ts_close", how="left", maintain_order="left")
    return SuiteResult(res.events, res.state_updates, feats, res.seconds)


# ----------------------------------------------------------------------------- indexing of detector output

@dataclass
class _Lvl:
    price: float
    side: str
    group: str
    ltype: str
    scale: str | None
    swept_at: dt.datetime | None = None


@dataclass
class _Fvg:
    eid: str
    d: int
    top: float
    bottom: float
    known_idx: int
    anchor_idx: int
    ended: bool = False


@dataclass
class _S1:
    eid: str
    idx: int
    level_id: str
    level: float
    group: str
    ltypes: tuple[str, ...]
    s0_at: dt.datetime
    kz: str | None


@dataclass
class _Setup:
    d: int
    s1: _S1
    s2_id: str
    s2_idx: int
    s2_disp: bool
    ob: dict | None
    s3_idx: int
    extreme: float
    zone: tuple[float, float, str, str] | None = None  # top, bottom, type, s3_event_id


def _index_events(res: SuiteResult) -> tuple[dict, dict]:
    """known_at -> [(kind, row, attrs)] and known_at -> [(event_id, changes)] for the types the generator reads."""
    ev_at: dict[dt.datetime, list] = defaultdict(list)
    for r in res.events.iter_rows(named=True):
        t = r["type"]
        kind = {"liq_level": "lvl", "sweep_breach": "s1", "order_block": "ob", "fvg": "fvg"}.get(t)
        if t in ("bos", "choch") and r["detector"] == "structure":
            kind = "st"
        if kind is not None:
            ev_at[r["known_at"]].append((kind, r, json.loads(r["attrs"])))
    up_at: dict[dt.datetime, list] = defaultdict(list)
    for u in res.state_updates.iter_rows(named=True):
        if u["detector"] in ("registry", "equal_levels", "fvg"):
            up_at[u["known_at"]].append((u["event_id"], json.loads(u["changes"])))
    return ev_at, up_at


# ----------------------------------------------------------------------------- the state machine

class _Gen:
    """One causal pass over the bars. At bar i it reads detector output with known_at == ts[i] and bar columns <= i."""

    def __init__(self, bars: pl.DataFrame, res: SuiteResult, tf: str, p: SetupParams) -> None:
        self.p, self.res, self.tf = p, res, tf
        self.ts = bars["ts_close"].to_list()
        self.ts_idx = {t: i for i, t in enumerate(self.ts)}
        self.col = {c: bars[c].to_list() for c in ("ts_open", "mid_o", "mid_h", "mid_l", "mid_c", "ask_l", "bid_h")}
        f = res.features
        assert f["ts_close"].to_list() == self.ts, "features must be row-aligned with bars"
        n = len(self.ts)
        hcol = f"htf_{p.htf}_{p.htf_scale}_state"
        self.htf = f[hcol].to_list() if (p.require_htf or hcol in f.columns) else [None] * n
        kzc = {k: f[f"sess_kz_{k}"].to_list() for k in KZ_NAMES}
        self.kz = [next((k for k in KZ_NAMES if kzc[k][i] == 1), None) for i in range(n)]
        zeros = [0] * n
        if p.block_news and "sess_news_in_blackout" not in f.columns:
            raise ValueError("block_news=True but the suite carries no news calendar (pass news_events to run_inputs "
                             "/ generate_setups_ex, or set block_news=False)")
        self.blackout = f["sess_news_in_blackout"].to_list() if "sess_news_in_blackout" in f.columns else zeros
        self.rollover = f["sess_in_rollover"].to_list()
        self.lv: dict[str, _Lvl] = {}
        self.fvgs: list[_Fvg] = []
        self.fvg_by_id: dict[str, _Fvg] = {}
        self.pend: dict[int, list[_S1]] = {1: [], -1: []}
        self.forming: list[_Setup] = []
        self.active: list[_Setup] = []
        self.rows: list[dict] = []
        self.drops: Counter = Counter()
        self.funnel: Counter = Counter()
        self.state_since = self.ts[0] if n else None
        self.prev_state: Any = None
        self.crt_cur: dict | None = None
        self.crt_done: dict[int, dict] = {}
        self.crt_ord = -1
        self.bar_ord: list[int] = []

    # ---- inputs at bar i
    def _apply(self, i: int, ev_at: dict, up_at: dict) -> None:
        for kind, r, a in ev_at.get(self.ts[i], ()):
            if kind == "lvl":
                self.lv[r["event_id"]] = _Lvl(r["price"], a["side"], a["group"], a["level_type"], a.get("scale"))
            elif kind == "fvg":
                g = _Fvg(r["event_id"], r["direction"], r["top"], r["bottom"], i, self.ts_idx.get(r["anchor_at"], i))
                self.fvgs.append(g)
                self.fvg_by_id[g.eid] = g
        for eid, ch in up_at.get(self.ts[i], ()):
            if eid in self.lv:
                lv = self.lv[eid]
                lv.price = ch.get("level", lv.price)
                if ch.get("swept_kind") == "breach":
                    lv.swept_at = self.ts[i]
            elif eid in self.fvg_by_id and ch.get("ended_at") is not None:
                self.fvg_by_id[eid].ended = True

    def _crt_fold(self, i: int) -> None:
        c, ts = self.col, self.ts[i]
        cur = self.crt_cur
        if cur is not None and c["ts_open"][i] >= cur["close"]:  # closing bar missing: bucket completes late
            self.crt_done[cur["ord"]], cur = cur, None
        if cur is None:
            self.crt_ord += 1
            o, cl = htf_bounds(self.p.crt_htf, c["ts_open"][i])
            cur = {"ord": self.crt_ord, "close": cl, "o": c["mid_o"][i], "h": c["mid_h"][i], "l": c["mid_l"][i], "c": c["mid_c"][i]}
        else:
            cur["h"], cur["l"], cur["c"] = max(cur["h"], c["mid_h"][i]), min(cur["l"], c["mid_l"][i]), c["mid_c"][i]
        self.bar_ord.append(cur["ord"])
        if ts == cur["close"]:
            self.crt_done[cur["ord"]], cur = cur, None
        self.crt_cur = cur

    # ---- stages
    def _s2(self, i: int, ev_at: dict) -> None:
        p, ts = self.p, self.ts[i]
        obs = [(r, a) for k, r, a in ev_at.get(ts, ()) if k == "ob"]
        for kind, r, a in ev_at.get(ts, ()):
            if kind != "st" or a["scale"] != p.scale:
                continue
            ok = r["type"] == "choch" or (p.allow_bos and a["disp_aligned"])
            if not ok:
                continue
            d = r["direction"]
            pend = [s for s in self.pend[d] if 1 <= i - s.idx <= p.W1]
            if not pend:
                self.funnel["s2_without_s1"] += 1
                continue
            s1 = pend[-1]
            self.pend[d] = []  # every pending sweep of this side is explained by this break
            ob = next(((o, oa) for o, oa in obs if oa["break_event_id"] == r["event_id"]
                       and json.loads(o["state"]).get("invalidated_at") is None), None)  # skip zones dead at birth
            lo, hi = s1.idx, i + 1
            ext = min(self.col["mid_l"][lo:hi]) if d > 0 else max(self.col["mid_h"][lo:hi])
            st = _Setup(d, s1, r["event_id"], i, bool(a["disp"]), ob[0] if ob and p.use_ob else None, i + p.s3_wait_bars, ext)
            self.funnel["s2"] += 1
            self.forming.append(st)

    def _s1(self, i: int, ev_at: dict) -> None:
        p, ts = self.p, self.ts[i]
        for kind, r, a in ev_at.get(ts, ()):
            if kind != "s1":
                continue
            d = -r["direction"]
            grp, scl = tuple(a["groups"]), tuple(a["scales"])  # merged same-price sources, primary first
            ok = [k for k, g in enumerate(grp) if g != "placebo" and (p.s1_groups is None or g in p.s1_groups)]
            ok_sw = [k for k in ok if grp[k] != "swing" or scl[k] in p.s1_swing_scales]
            why = None
            if not ok:
                why = "group"
            elif not ok_sw:
                why = "swing_scale"
            k0 = ok_sw[0] if ok_sw else (ok[0] if ok else 0)  # primary preferred (sources are in precedence order)
            g = grp[k0]
            if why:
                pass
            elif p.s1_min_pen_atr > 0 and not a["penetration_atr"] >= p.s1_min_pen_atr:
                why = "penetration"
            elif p.s1_close_back and a["close_beyond"]:
                why = "no_close_back"
            elif p.require_htf and self.htf[i] != d:
                why = "htf"
            self.funnel[f"s1:{g}"] += 1
            if why:
                self.funnel[f"s1_rejected:{why}"] += 1
                continue
            self.pend[d].append(_S1(r["event_id"], i, a["level_ids"][k0], r["price"], g, tuple(a["level_types"]), self.state_since, self.kz[i]))
            self.funnel["s1"] += 1

    def _zone(self, st: _Setup, i: int) -> bool:
        p = self.p
        fv = None
        if p.use_fvg:
            cands = [g for g in self.fvgs if g.d == st.d and not g.ended and st.s1.idx < g.anchor_idx <= st.s2_idx and g.known_idx <= i]
            fv = max(cands, key=lambda g: g.known_idx, default=None)
        ob = st.ob
        if ob is not None and fv is not None:
            hi, lo = min(ob["top"], fv.top), max(ob["bottom"], fv.bottom)
            if lo < hi:
                st.zone = (hi, lo, "ob+fvg", f"{ob['event_id']}|{fv.eid}")
                return True
            ob, fv = (ob, None) if p.zone_pref == "ob" else (None, fv)
        if ob is not None:
            st.zone = (ob["top"], ob["bottom"], "ob", ob["event_id"])
        elif fv is not None:
            st.zone = (fv.top, fv.bottom, "fvg", fv.eid)
        return st.zone is not None

    def _s3(self, i: int) -> None:
        keep = []
        for st in self.forming:
            if i < st.s3_idx:
                keep.append(st)
            elif self._zone(st, i):
                self.funnel["s3"] += 1
                self.active.append(st)
            else:
                self.funnel["s3_no_zone"] += 1
        self.forming = keep

    def _s4(self, i: int) -> None:
        p, c = self.p, self.col
        keep = []
        for st in self.active:
            if i <= st.s3_idx:  # S4 is strictly after S3 (also covers a setup finalized on this very bar)
                keep.append(st)
                continue
            top, bot, _, _ = st.zone
            if i - st.s3_idx > p.W2:
                self.funnel["s4_expired"] += 1
                continue
            if (c["mid_c"][i] < bot) if st.d > 0 else (c["mid_c"][i] > top):  # close through the far edge (d-0702)
                self.funnel["s4_invalidated"] += 1
                continue
            touch = (c["ask_l"][i] <= top) if st.d > 0 else (c["bid_h"][i] >= bot)  # executable side (d-e3d1)
            gate = None
            if touch:
                if self.kz[i] not in p.killzones:
                    gate = "killzone"
                elif p.block_news and self.blackout[i] == 1:
                    gate = "news_blackout"
                elif p.block_rollover and self.rollover[i] == 1:
                    gate = "rollover"
            if touch and gate is None:
                self._emit(st, i)
                continue
            if gate:
                self.funnel[f"s4_touch_gated:{gate}"] += 1
            keep.append(st)
        self.active = keep

    # ---- candidate
    def _emit(self, st: _Setup, i: int) -> None:
        p, d = self.p, st.d
        top, bot, ztype, s3_id = st.zone
        entry = self.col["mid_c"][i]
        buf = p.sl_buffer_pips * p.pip
        far = bot if d > 0 else top
        base = {"sweep": st.extreme, "zone": far, "widest": min(st.extreme, far) if d > 0 else max(st.extreme, far)}[p.sl_mode]
        sl = base - d * buf
        side = "BSL" if d > 0 else "SSL"
        opp = [v.price for v in self.lv.values() if v.side == side and v.swept_at is None and v.group != "placebo"
               and (p.tp_groups is None or v.group in p.tp_groups) and (v.price - entry) * d > 0]
        tp = (min(opp) if d > 0 else max(opp)) if opp else None
        reason = None
        if (entry - sl) * d <= 0:
            reason = "sl_wrong_side"
        elif tp is None:
            reason = "tp_no_level"
        else:
            rr = abs(tp - entry) / abs(entry - sl)
            reason = "rr_nonpositive" if rr <= 0 else ("rr_below_min" if rr < p.min_rr else None)
        if reason:
            self.drops[reason] += 1
            return
        warm = self.ts[i] < self.ts[0] + dt.timedelta(days=p.warmup_days)
        if warm and p.drop_warmup:
            self.funnel["warmup_dropped"] += 1
            return
        s1, ts = st.s1, self.ts[i]
        key = "|".join(("cand", str(d), s1.eid, st.s2_id, s3_id, ts.isoformat()))
        row = {
            "candidate_id": "cand-" + hashlib.sha1(key.encode()).hexdigest()[:16], "known_at": ts, "tf": self.tf,
            "direction": d, "entry_ref": entry, "sl": sl, "tp": tp,
            "s0_at": s1.s0_at, "s1_at": self.ts[s1.idx], "s2_at": self.ts[st.s2_idx], "s3_at": self.ts[st.s3_idx], "s4_at": ts,
            "s1_event_id": s1.eid, "s2_event_id": st.s2_id, "s3_event_id": s3_id,
            "zone_top": top, "zone_bottom": bot, "zone_type": ztype, "sweep_group": s1.group,
            "killzone": self.kz[i], "rr": rr, **self._slices(st, i), "warmup": warm,
        }
        self.funnel["candidates"] += 1
        self.rows.append(row)

    # ---- evaluation slices (never features): causal functions of what is known at S4
    def _slices(self, st: _Setup, i: int) -> dict[str, bool]:
        d, s1, c = st.d, st.s1, self.col
        ztype = st.zone[2]
        has_fvg = "fvg" in ztype
        # CRT: C2 = the HTF candle holding the sweep, complete by S4; it wicked beyond C1 and closed back inside C1.
        o2 = self.bar_ord[s1.idx]
        c1, c2 = self.crt_done.get(o2 - 1), self.crt_done.get(o2)
        crt = False
        if c1 and c2:
            crt = (c2["l"] < c1["l"] and c1["l"] < c2["c"] < c1["h"]) if d > 0 else (c2["h"] > c1["h"] and c1["l"] < c2["c"] < c1["h"])
        # Silver Bullet: the zone is fixed and entered inside the same NY window, and it contains an FVG.
        w3, w4 = _sb_window(self.ts[st.s3_idx]), _sb_window(self.ts[i])
        sb = has_fvg and w3 is not None and w3 == w4
        # ICT 2022: displaced break (MSS) leaves an FVG; sweep and entry sit in the same (non-Asia) killzone.
        m22 = st.s2_disp and has_fvg and s1.kz not in (None, "asia") and s1.kz == self.kz[i]
        # Unicorn proxy (breakers dropped, d-309d): OB and FVG overlap, the zone is their intersection.
        uni = ztype == "ob+fvg"
        # AMD: London sweeps the Asian extreme (Judas) and the S2 close is back beyond it (re-entry of the range).
        want = "asia_low" if d > 0 else "asia_high"
        back = (c["mid_c"][st.s2_idx] - s1.level) * d > 0
        amd = want in s1.ltypes and s1.kz == "london" and back
        return {"slice_crt": crt, "slice_silver_bullet": sb, "slice_2022_model": m22, "slice_unicorn": uni, "slice_amd": amd}

    # ---- driver
    def run(self) -> None:
        ev_at, up_at = _index_events(self.res)
        for i, ts in enumerate(self.ts):
            self._apply(i, ev_at, up_at)
            self._crt_fold(i)
            hs = self.htf[i]
            if hs != self.prev_state:
                self.state_since, self.prev_state = ts, hs
            for d in (1, -1):  # expire sweeps older than W1 bars
                self.pend[d] = [s for s in self.pend[d] if i - s.idx <= self.p.W1]
            self._s4(i)
            self._s3(i)
            self._s2(i, ev_at)
            if self.p.s3_wait_bars == 0:
                self._s3(i)
            self._s1(i, ev_at)


def _sb_window(t: dt.datetime) -> int | None:
    m = t.astimezone(NY)
    mins = m.hour * 60 + m.minute
    for k, (a, b) in enumerate(SB_WINDOWS):
        if a <= mins < b:
            return k
    return None


SB_WINDOWS = ((3 * 60, 4 * 60), (10 * 60, 11 * 60), (14 * 60, 15 * 60))  # NY wall clock, research 04 §8

_SCHEMA = {
    "candidate_id": pl.String, "known_at": UTC_US, "tf": pl.String, "direction": pl.Int8, "entry_ref": pl.Float64,
    "sl": pl.Float64, "tp": pl.Float64, "s0_at": UTC_US, "s1_at": UTC_US, "s2_at": UTC_US, "s3_at": UTC_US, "s4_at": UTC_US,
    "s1_event_id": pl.String, "s2_event_id": pl.String, "s3_event_id": pl.String, "zone_top": pl.Float64,
    "zone_bottom": pl.Float64, "zone_type": pl.String, "sweep_group": pl.String, "killzone": pl.String, "rr": pl.Float64,
    "slice_crt": pl.Boolean, "slice_silver_bullet": pl.Boolean, "slice_2022_model": pl.Boolean, "slice_unicorn": pl.Boolean,
    "slice_amd": pl.Boolean, "warmup": pl.Boolean,
}


def generate_setups_ex(bars: pl.DataFrame, tf: str, params: SetupParams | None = None, *, suite: SuiteResult | None = None,
                       news_events: pl.DataFrame | None = None) -> SetupResult:
    """Candidates plus drop/funnel counters. `suite` reuses an existing `run_inputs` result (then `news_events` is
    ignored: the blackout comes from whatever sessions features that result carries)."""
    p = params or SetupParams()
    res = suite if suite is not None else run_inputs(bars, tf, news_events)
    g = _Gen(bars, res, tf, p)
    if bars.height:
        g.run()
    df = pl.DataFrame(g.rows, schema=_SCHEMA).sort("known_at", "candidate_id")
    return SetupResult(df, g.drops, g.funnel, p)


def generate_setups(bars: pl.DataFrame, tf: str, params: SetupParams | None = None, **kw: Any) -> pl.DataFrame:
    """The P2.4 contract: one row per candidate (see module doc and `_SCHEMA`)."""
    return generate_setups_ex(bars, tf, params, **kw).candidates
