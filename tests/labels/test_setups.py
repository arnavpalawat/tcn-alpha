import pytest

from tcn_alpha.labels.setups import SetupParams, run_inputs
from tcn_alpha.smc.testing import random_bars


def test_params_roundtrip_and_validation():
    p = SetupParams(W1=8, s1_groups=("round", "pd"))
    d = p.as_dict()
    assert d["W1"] == 8 and d["W2"] == 24 and d["s1_groups"] == ["round", "pd"]
    assert p.trial_key() == SetupParams(W1=8, s1_groups=("round", "pd")).trial_key() != SetupParams().trial_key()
    for bad in ({"W1": 0}, {"sl_mode": "x"}, {"killzones": ("nope",)}, {"use_ob": False, "use_fvg": False}):
        with pytest.raises(ValueError):
            SetupParams(**bad)


def test_run_inputs_has_every_detector_and_session_features():
    bars = random_bars(120, seed=1)
    res = run_inputs(bars, "M5")
    assert res.features.height == bars.height
    assert {"htf_H1_int_state", "sess_kz_london", "sess_in_rollover"} <= set(res.features.columns)
    assert res.events.height > 0
