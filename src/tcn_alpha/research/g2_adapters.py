"""Gate 2 adapters: thin glue from the run directory to the P2.5 / P2.6 / P2.7 module APIs on main.

Each adapter reads its inputs (data loaded ONCE through the guarded loaders, cached in `_Ctx`), calls the module, and
writes raw results under run_dir/results/. A rename in a module is a one-line change here. Tests pre-fill `_Ctx.cache`
("data", "costs", "suite") so the real module functions run on tiny synthetic inputs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from tcn_alpha.research import baselines as bl
from tcn_alpha.validation import trials

PRIMARY = "default"  # primary variant (default setup rules), d-0c31 (a)
INSTRUMENT = "EUR_USD"


def safe(x):
    """JSON-safe: numpy -> python, NaN/inf -> None, frames -> row dicts."""
    if isinstance(x, pl.DataFrame):
        return safe(x.to_dicts())
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    if isinstance(x, (dt.datetime, dt.date, Path)):
        return str(x)
    return None if isinstance(x, float) and not math.isfinite(x) else x


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(obj), indent=1, sort_keys=True), encoding="utf-8")


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing Gate 2 result {path}; run_all must complete before aggregate")
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Ctx:
    run_dir: Path
    manifest: dict
    log_path: Path
    seed: int = 0
    k_draws: int = 200
    premise_variants: tuple[str, ...] = (PRIMARY,)
    engine_check: bool = True
    n_boot: int | None = None  # None: each module's own default
    premise_config: object | None = None  # None: PremiseConfig(heads=("logit", "ridge"), seed=seed)
    cache: dict = field(default_factory=dict)

    def data(self):
        """(bars, s5) for the whole development split via the guarded loader; loaded once."""
        if "data" not in self.cache:
            from tcn_alpha.backtest.engine import load_data
            from tcn_alpha.data import splits
            self.cache["data"] = load_data(INSTRUMENT, self.manifest["tf"], splits.SPLIT.dev_start, splits.SPLIT.dev_end, "development")
        return self.cache["data"]

    def costs(self):
        if "costs" not in self.cache:
            from tcn_alpha import config
            from tcn_alpha.backtest.costs import CostModel
            self.cache["costs"] = CostModel.from_data_root(config.data_dir(), INSTRUMENT)
        return self.cache["costs"]

    def suite(self):
        """Per-bar features + events of the detector suite on the development bars (premise inputs)."""
        if "suite" not in self.cache:
            from tcn_alpha.smc import suite
            self.cache["suite"] = suite.run_suite(self.data()[0], self.manifest["tf"])
        return self.cache["suite"]


def p26(ctx: Ctx) -> None:
    """P2.6: detector experiments (round numbers, sweeps, displacement; trials only) + the PIVOT time/volatility test."""
    from tcn_alpha.data import news
    from tcn_alpha.research import detector_experiments as de
    from tcn_alpha.research import time_vol
    out, bars = ctx.run_dir / "results" / "p2_6", ctx.data()[0]
    cost = de.model_cost(ctx.costs())
    kw = {"seed": ctx.seed, "log_path": ctx.log_path, **({"n_boot": ctx.n_boot} if ctx.n_boot else {})}
    events, updates = de.run_detectors(bars, ctx.manifest["tf"])
    de.write_reports(de.run_all(bars, events, updates, cost, **kw), out)
    tv = time_vol.time_vol_experiment(bars, news.load_events(), cost, **kw)
    (out / "time_vol.md").write_text(time_vol.render_markdown(tv), encoding="utf-8")
    write_json(out / "time_vol.json", {"buckets": tv.buckets, "directional": tv.directional, "pivot_survives": tv.pivot_survives,
                                       "directional_survives": tv.directional_survives, "meta": tv.meta})


def p27(ctx: Ctx) -> None:
    """P2.7 premise on the primary variant's labelled candidates. prior_trials = trials already in the Gate 2 log
    when this step starts (d-e7e2), so rule 1 deflates over nearly every Phase 2 trial."""
    from tcn_alpha.research import premise as P
    bars, sres = ctx.data()[0], ctx.suite()
    cfg = ctx.premise_config or P.PremiseConfig(heads=("logit", "ridge"), seed=ctx.seed)
    prior = trials.count_trials(log_path=ctx.log_path)
    for v in ctx.premise_variants:
        cands = pl.read_parquet(ctx.run_dir / v / "labeled_all.parquet")
        out = P.run_premise_test(cands, sres.features, bars, log_path=ctx.log_path, config=cfg, prior_trials=prior,
                                 experiment="p2_7/premise_test")
        zones = P.zone_vs_random(P.zones_from_events(sres.events), bars)
        P.write_report(ctx.run_dir / "results" / "p2_7" / f"{v}.md", out, P.premise_verdict(out, zones, head="logit"), zones)


def diff_and_teff(res) -> tuple[np.ndarray, float]:
    """The per-trade SMC-minus-random differential and T_eff that run_baselines fed its DSR (BaselineResult.diff/.t_eff)."""
    if getattr(res, "diff", None) is None or not hasattr(res, "t_eff"):
        raise ValueError("BaselineResult lacks diff/t_eff; the rule-2 DSR of record cannot be recomputed")
    return np.asarray(res.diff, dtype=float), float(res.t_eff if res.t_eff is not None else math.nan)


def p25(ctx: Ctx) -> None:
    """P2.5 baselines for each manifest variant; candidates = pipeline candidates_all.parquet."""
    from tcn_alpha.data import news
    from tcn_alpha.research.pipeline import S5_COLS
    bars, s5 = ctx.data()
    s5 = None if s5 is None else s5.select(S5_COLS)
    tf, lab = ctx.manifest["tf"], ctx.manifest["label"]
    gates = {tf: bl.session_gate_features(bars, tf, news.load_events())}
    for v, vm in ctx.manifest["variants"].items():
        cfg = bl.BaselineConfig.from_setup(vm["setup_params"], lab["horizon"], k_draws=ctx.k_draws, seed=ctx.seed,
                                           weekend_exit=lab.get("weekend_exit", True))
        cands = pl.read_parquet(ctx.run_dir / v / "candidates_all.parquet")
        res = bl.run_baselines(cands, {tf: bars}, s5, cfg, ctx.costs(), session_features=gates, setup_params=vm["setup_params"],
                               log_path=ctx.log_path, variant=v, engine_check=ctx.engine_check)
        d = ctx.run_dir / "results" / "p2_5" / v
        d.mkdir(parents=True, exist_ok=True)
        diff, te = diff_and_teff(res)
        np.savez(d / "diff.npz", diff=diff, t_eff=te)
        bl.write_report(res, d / "report.md", f"P2.5 baselines: variant {v}")
        write_json(d / "summary.json", {"verdict": res.verdict, "fold_wins": res.fold_wins, "era": res.era, "real": res.real,
                                        "exclusions": res.exclusions, "n_candidates": res.n_candidates, "variant": v,
                                        "dsr_inrun": dataclasses.asdict(res.dsr) if res.dsr else None,
                                        "trial_ids": [t["trial_id"] for t in res.trials]})
