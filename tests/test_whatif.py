"""Slowing down, checked by hand."""
import numpy as np
import pytest

from sve.whatif import change_speed, saving

SHIP = {"power": 10_000, "speed": 20, "delta": 1.0, "aux": [0, 0], "boiler": [0, 0], "weather": 1.0, "era": 2}


def test_ten_percent_slower_by_hand():
    # 100 nm at 16 kn takes 6.25 h, at 14.4 kn 6.944 h: 0.694 h more.
    # load at 16 kn = 0.8^3 / 0.917 = 0.558342, at 14.4 kn x 0.729 = 0.407031
    # engine work falls by 1 - 0.9^2 = 19%. Fuel per kWh rises: the correction goes from
    # 0.455*0.558342^2 - 0.71*0.558342 + 1.28 = 1.025421 to 1.066389
    # fuel ratio = 0.81 * 1.066389 / 1.025421 = 0.842362
    r = change_speed(np.full(10, 16.0), np.full(10, 0.625), 1.0, SHIP, 0.9)
    assert r["change"] == pytest.approx(0.842362 - 1, abs=1e-5)
    assert r["extra_hours"] == pytest.approx(0.6944, abs=1e-4)


def test_too_slow_for_the_method():
    assert change_speed(np.array([9.0]), np.array([1.0]), 1.0, SHIP, 0.8) is None  # 7.2 kn is 5% load


def test_saving_scales_the_range():
    assert saving(-0.2, 100, 80, 130) == pytest.approx((20, 16, 26))
