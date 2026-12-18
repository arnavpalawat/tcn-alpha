import numpy as np
import polars as pl
import pytest

from tcn_alpha.models import contract as C


def test_synthetic_dataset_shapes_and_planted_effect():
    ds = C.synthetic_dataset(2000, signal=2.0)
    assert ds.concepts.shape == (2000, 8) and ds.windows.shape == (2000, 32, 6)
    y = ds.y
    hi, lo = ds.concepts[:, 0] > 0, ds.concepts[:, 0] <= 0
    assert y[hi].mean() > y[lo].mean() + 0.2
    assert np.array_equal(ds.windows[:, -1, 0], ds.concepts[:, 0])


def test_take_and_validation():
    ds = C.synthetic_dataset(50)
    sub = ds.take([1, 3, 5])
    assert sub.meta.height == 3 and sub.concepts.shape == (3, 8)
    with pytest.raises(ValueError, match="sorted"):
        ds.take([5, 1])
    with pytest.raises(ValueError, match="concepts"):
        C.Dataset(ds.meta, ds.concepts[:, :2], ds.context, ds.windows, ds.concept_names, ds.context_names, ds.window_features)


def test_check_oos():
    ds = C.synthetic_dataset(4)
    oos = pl.DataFrame({"candidate_id": ds.meta["candidate_id"], "known_at": ds.meta["known_at"], "fold": [0] * 4,
                        "model": ["logit"] * 4, "seed": [0] * 4, "p": [0.1, 0.5, 0.9, 1.0], "y": ds.y,
                        "ret_R": ds.meta["ret_R"]}, schema=C.OOS_SCHEMA)
    C.check_oos(oos)
    with pytest.raises(ValueError, match="duplicate"):
        C.check_oos(pl.concat([oos, oos]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        C.check_oos(oos.with_columns(pl.lit(1.5).alias("p")))
