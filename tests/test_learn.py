"""The learned model must find a known rule, and never use a ship's own report."""
import numpy as np
import pandas as pd
import pytest

from sve.learn import held_out, predict_unseen, quality


@pytest.fixture
def register():
    rng, n = np.random.default_rng(1), 500
    s = pd.DataFrame({"imo": range(n), "ship_type": "Bulk carrier", "tonnage": 30_000 * rng.lognormal(0, 0.5, n),
                      "built": rng.integers(1990, 2024, n).astype(float), "reported_speed": rng.uniform(9, 14, n)})
    s["reported_kg_per_nm"] = 90 * (s.tonnage / 30_000) ** 0.6 * (s.reported_speed / 11) ** 1.8 * rng.lognormal(0, 0.1, n)
    return s


def test_finds_a_known_rule(register):
    q = quality(held_out(register).ratio)
    assert q["median"] == pytest.approx(1, abs=0.02)
    assert q["half_range"] == pytest.approx(0.165, abs=0.02)  # 1.645 standard deviations of 10% scatter


def test_own_report_does_not_influence_the_estimate(register):
    ships = register.assign(usual_speed=12.0)
    before = predict_unseen(register, ships)
    changed = register.copy()
    changed.loc[7, "reported_kg_per_nm"] *= 3
    after = predict_unseen(changed, ships)
    assert after[7] == pytest.approx(before[7])
    assert not np.allclose(after, before)  # but it does influence others


def test_unknown_tonnage_gives_no_prediction(register):
    register.loc[3, "tonnage"] = np.nan
    assert np.isnan(predict_unseen(register, register.assign(usual_speed=12.0))[3])
