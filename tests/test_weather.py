"""Wind and current, checked by hand and by common sense."""
import numpy as np
import pandas as pd
import pytest

from sve.weather import beaufort, bearing, between, effect, speed_loss

SHIP = {"power": 10_000, "speed": 15, "delta": 1.0, "weather": 0.867, "era": 2}


class V:
    ship_type, length, beam = "Oil tanker", 200.0, 32.0


def voyage(wind=0.0, wind_from=0.0, current=0.0, current_to=0.0):
    """One hour due north at 12 knots."""
    points = pd.DataFrame({"lat": [55.0, 55.2], "lon": 11.0, "wind_speed_10m": wind, "wind_direction_10m": wind_from,
                           "ocean_current_velocity": current, "ocean_current_direction": current_to})
    return effect(points, np.array([12.0]), np.array([1.0]), 1.0, 11.0, V, SHIP)


def test_head_wind_by_hand():
    # Beaufort 5, wind from ahead, tanker of 200 m at 12 kn, 56320 m3:
    # Fn = 6.17333 / sqrt(9.80665 * 200) = 0.139396
    # CU = 2.6 - 13.1*Fn - 15.1*Fn^2 = 0.480490,  direction = 1
    # form = 0.5*5 + 5^6.5 / (2.7 * 56320^(2/3)) = 2.5 + 34938.56/3967.2 = 11.3069
    # loss = 0.480490 * 11.3069 % = 5.4329 %
    wind = 0.836 * 5**1.5
    assert beaufort(wind) == pytest.approx(5)
    assert float(speed_loss(np.array([wind]), np.array([0.0]), np.array([12.0]), "Oil tanker", 200, 56_320)[0]) == pytest.approx(0.0543, abs=2e-4)


def test_directions():
    assert bearing(np.array([55, 56.0]), np.array([11, 11.0]))[0] == pytest.approx(0)
    assert bearing(np.array([55, 55.0]), np.array([11, 12.0]))[0] == pytest.approx(90)
    assert between(350, 10) == between(10, 350) == 20


def test_calm_sea_needs_less_than_average_weather_and_head_wind_more():
    calm, tail, head = voyage(), voyage(wind=15, wind_from=180), voyage(wind=15, wind_from=0)
    assert calm < 1 and calm <= tail < head


def test_current_against_the_ship_costs_fuel():
    # 1 knot (0.514 m/s) of current: 13 instead of 12 kn through the water, or 11
    against, along = voyage(current=0.514444, current_to=180), voyage(current=0.514444, current_to=0)
    assert against / voyage() == pytest.approx((13 / 12) ** 3, rel=0.05)
    assert along / voyage() == pytest.approx((11 / 12) ** 3, rel=0.05)
