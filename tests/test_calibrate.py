"""The correction must recover a known bias and must be judged only on ships it has not seen."""
import numpy as np
import pandas as pd
import pytest

from sve.calibrate import compare, cross_validate, fit, model_at_reported_speed, summary


@pytest.fixture
def ships():
    n, rng = 200, np.random.default_rng(1)
    s = pd.DataFrame({"imo": range(n), "ship_type": "Bulk carrier", "length": 190.0, "beam": 32.0, "tonnage": np.nan, "built": 2010.0,
                      "capacity": 50_000.0, "draught_ratio": 0.9, "reported_speed": rng.uniform(9, 13, n)})
    # the fleet burns 1.3 times what the model says, and single ships scatter by about 15%
    s["reported_kg_per_nm"] = s.apply(model_at_reported_speed, axis=1) * 1.3 * rng.lognormal(0, 0.15, n)
    return s


def test_recovers_a_known_bias(ships):
    assert np.median(fit(compare(ships))["Bulk carrier, small"]) == pytest.approx(1.3, rel=0.03)


def test_held_out_ships_are_unbiased_and_covered(ships):
    row = summary(cross_validate(compare(ships)), "ship_type").loc["Bulk carrier"]
    assert row.published == pytest.approx(1 / 1.3, rel=0.03)
    assert row.corrected == pytest.approx(1, abs=0.04)
    assert row.inside == pytest.approx(0.9, abs=0.06)


def test_a_ship_never_influences_its_own_check(ships):
    s = compare(ships)
    before = cross_validate(s).set_index("imo").corrected
    s.loc[s.imo == 7, "ratio"] *= 3
    after = cross_validate(s).set_index("imo").corrected
    assert after[7] == pytest.approx(before[7] / 3)


def test_reporting_errors_are_ignored(ships):
    ships.loc[0, "reported_kg_per_nm"] *= 1000
    assert 0 not in compare(ships).imo.tolist()
