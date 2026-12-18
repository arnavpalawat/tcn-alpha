import datetime as dt

import numpy as np
import polars as pl
import pytest

from tcn_alpha.live.risk import RiskConfig
from tcn_alpha.models import contract as C
from tcn_alpha.models.ensemble import calibrate, combine
from tcn_alpha.models.sizing import size

T0 = dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)


def oos(p, y, fold, model="m", seed=0, ids=None):
    n = len(p)
    ids = ids or [f"c{i}" for i in range(n)]
    return pl.DataFrame({"candidate_id": ids, "known_at": [T0 + dt.timedelta(hours=i) for i in range(n)],
                         "fold": np.asarray(fold, dtype=np.int32), "model": [model] * n,
                         "seed": np.full(n, seed, dtype=np.int32), "p": np.asarray(p, float),
                         "y": np.asarray(y, dtype=np.int8), "ret_R": np.zeros(n)}, schema=C.OOS_SCHEMA)


def planted(n_per=120, folds=4, flip_from=None, seed=0):
    rng = np.random.default_rng(seed)
    n = n_per * folds
    fold = np.repeat(np.arange(folds), n_per)
    latent = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < latent).astype(int)
    if flip_from is not None:
        m = fold >= flip_from
        y[m] = 1 - y[m]  # inverted relationship in future folds
    pa = np.clip(latent + rng.normal(0, 0.05, n), 0.01, 0.99)
    pb = np.clip(latent + rng.normal(0, 0.05, n), 0.01, 0.99)
    return [oos(pa, y, fold, "a"), oos(pb, y, fold, "b")]


def test_mean_of_identical_members_is_member():
    p = np.random.default_rng(1).uniform(0, 1, 40)
    f = [oos(p, np.zeros(40), np.zeros(40), "a", s) for s in (0, 1, 2)]
    out = combine(f, method="mean", abstain_sd=0.01).sort("candidate_id")
    ref = f[0].sort("candidate_id")
    assert np.allclose(out["p_ens"].to_numpy(), ref["p"].to_numpy())
    assert (out["sd"].to_numpy() < 1e-12).all() and not out["abstain"].any()
    assert (out["n_models"] == 3).all()


def test_abstain_on_disagreement():
    fa = oos([0.5, 0.5], [0, 1], [0, 0], "a")
    fb = oos([0.5, 0.9], [0, 1], [0, 0], "b")
    out = combine([fa, fb], method="mean", abstain_sd=0.1).sort("candidate_id")
    assert out["abstain"].to_list() == [False, True]
    assert combine([fa, fb], method="mean")["abstain"].sum() == 0


@pytest.mark.parametrize("fn", ["stack", "calibrate"])
def test_walk_forward_ignores_same_and_later_folds(fn):
    def run(frames):
        if fn == "stack":
            return combine(frames, method="stack", min_train=20).sort("candidate_id")
        return calibrate(combine(frames, method="mean"), min_train=20).sort("candidate_id")
    col = "p_ens" if fn == "stack" else "p_cal"
    base, flipped = run(planted()), run(planted(flip_from=2))
    first = base["fold"].to_numpy()
    assert base[col].is_null().to_numpy()[first == 0].all()  # first fold: no history
    for k in (1, 2):  # fold k depends only on folds < k; flip starts at fold 2
        m = first == k
        a, b = base[col].to_numpy()[m], flipped[col].to_numpy()[m]
        if k == 1:
            assert np.allclose(a, b)  # untouched by future inversion
    m2 = first >= 3  # fold 3 trains on inverted fold 2, so it must differ
    assert not np.allclose(base[col].to_numpy()[m2], flipped[col].to_numpy()[m2])
    # fold 2 itself is inverted but predicted from clean folds 0-1: identical
    m = first == 2
    assert np.allclose(base[col].to_numpy()[m], flipped[col].to_numpy()[m])


def test_stack_beats_chance_on_planted_signal():
    out = combine(planted(), method="stack", min_train=20).drop_nulls("p_ens")
    hi = out.filter(pl.col("p_ens") > 0.5)["y"].mean()
    lo = out.filter(pl.col("p_ens") <= 0.5)["y"].mean()
    assert hi > lo + 0.2


def test_isotonic_monotone_within_each_fold():
    out = calibrate(combine(planted(), method="mean"), min_train=20).drop_nulls("p_cal")
    assert out["fold"].n_unique() == 3  # each fold has its own earlier-folds-only fit
    for _, g in out.group_by("fold"):
        c = g.sort("p_ens")["p_cal"].to_numpy()
        assert (np.diff(c) >= -1e-12).all() and c.min() >= 0 and c.max() <= 1


def frame(p_cal, abstain):
    return pl.DataFrame({"p_cal": p_cal, "abstain": abstain})


GOOD = [0.2, -0.5, 0.3, 1.0] * 50  # 200 trades, positive mean, lower bound > 0 check below


def test_sizing_pre_reliability_fixed_and_zero_cases():
    f = size(frame([0.7, 0.7, 0.2, None], [False, True, False, False]), rr=1.5, closed_R=[])
    assert f["risk"].to_list() == [0.005, 0.0, 0.0, 0.0]
    assert f["exp_R"][0] == pytest.approx(0.7 * 1.5 - 0.3)


def test_sizing_thin_edge_lowers_below_fixed():
    f = size(frame([0.41], [False]), rr=1.5, closed_R=[])  # exp_R = 0.025, tiny quarter-Kelly
    assert 0 < f["risk"][0] < 0.005


def test_sizing_reliable_capped_at_1pct():
    rng = np.random.default_rng(0)
    hist = list(np.where(rng.random(300) < 0.7, 3.0, -1.0))  # strong, reliable edge: quarter-Kelly > 1%
    f = size(frame([0.9, 0.7], [False, False]), rr=3.0, closed_R=hist)
    r = f["risk"].to_numpy()
    assert (r <= RiskConfig().risk_cap + 1e-12).all() and r[0] == pytest.approx(0.01)
    assert size(frame([0.2], [True]), rr=3.0, closed_R=hist)["risk"][0] == 0.0


def test_sizing_unreliable_history_stays_fixed():
    hist = [1.0, -1.0] * 60  # n>=100 but mean 0 -> not reliable
    f = size(frame([0.9], [False]), rr=3.0, closed_R=hist)
    assert f["risk"][0] <= 0.005
