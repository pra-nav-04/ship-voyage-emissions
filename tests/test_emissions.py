"""Checks against cases worked out by hand or printed in the IMO study."""
import numpy as np
import pandas as pd
import pytest

from sve.ais import COLUMNS, clean, haversine_nm
from sve.emissions import estimate_size, load_correction, main_engine_load, ship_spec, voyage_fuel
from sve.uncertainty import leverage, simulate
from sve.voyages import segments

# A made-up ship with round numbers and no weather or fouling penalty.
SHIP = {"power": 10_000, "speed": 20, "delta": 1.0, "aux": [500, 800], "boiler": [0, 100], "weather": 1.0, "era": 2}
X = {"power": 10_000, "design_speed": 20, "resistance": 1.0, "main_sfc": 175, "aux_sfc": 185,
     "boiler_sfc": 320, "co2_factor": 3.206, "aux_scale": 1.0}


def test_constant_speed_voyage_by_hand():
    # 100 nm at 10 kn = 10 h, fully loaded.
    # load      = (10/20)^3                                  = 0.125
    # work      = 0.125 * 10000 kW * 10 h                    = 12500 kWh
    # correction= 0.455*0.125^2 - 0.710*0.125 + 1.280        = 1.198359375
    # main fuel = 12500 * 175 * 1.198359375 g                = 2.6214111 t
    # aux fuel  = 500 kW * 10 h * 185 g                      = 0.925 t
    # total     = 3.5464111 t,  CO2 = 3.5464111 * 3.206      = 11.3697940 t
    r = voyage_fuel([10] * 10, [1] * 10, 1.0, SHIP, X)
    assert r["main_kwh"] == pytest.approx(12_500)
    assert r["main_t"] == pytest.approx(2.6214111, rel=1e-6)
    assert r["aux_t"] == pytest.approx(0.925)
    assert r["fuel_t"] == pytest.approx(3.5464111, rel=1e-6)
    assert r["co2_t"] == pytest.approx(11.3697940, rel=1e-6)


@pytest.mark.parametrize("load, grams", [(0.10, 74_716), (0.50, 319_769), (0.80, 494_120), (1.00, 631_072)])
def test_published_case_imo_table_70(load, grams):
    # Chemical tanker, 3328 kW, SFC base 185 g/kWh, fuel per hour. IMO4 Annex N, p. 419.
    assert 3328 * load * 185 * load_correction(load) == pytest.approx(grams, rel=1e-3)


def test_doubling_speed_over_same_distance():
    slow = voyage_fuel([10] * 10, [1] * 10, 1.0, SHIP, X)     # 100 nm in 10 h
    fast = voyage_fuel([19.8] * 10, [10 / 19.8] * 10, 1.0, SHIP, X)
    ratio = 19.8 / 10                                          # just under 2, to stay below the 98% cap
    # 8x the power for half the time: engine work rises with the square of speed, about 4x
    assert fast["main_kwh"] / slow["main_kwh"] == pytest.approx(ratio**2)
    # fuel rises less than 4x, because the engine is more efficient at high load
    expected = ratio**2 * load_correction(0.99**3) / load_correction(0.125)
    assert fast["main_t"] / slow["main_t"] == pytest.approx(expected)
    assert expected < ratio**2


def test_draught_and_resistance_in_engine_load():
    # (0.8)^0.66 = 0.86306, * 0.5^3 = 0.107883, / (0.867*0.917) = 0.135695
    x = X | {"resistance": 1 / (0.867 * 0.917)}
    assert float(main_engine_load(10, 0.8, 1.0, x)) == pytest.approx(0.135695, rel=1e-4)


def test_study_rules_for_extreme_loads():
    assert voyage_fuel([5], [1], 1.0, SHIP, X)["main_t"] == 0                  # load 1.6% < 7%
    assert voyage_fuel([22], [1], 1.0, SHIP, X)["main_kwh"] == pytest.approx(9_800)   # 133% -> 98%
    assert voyage_fuel([40], [1], 1.0, SHIP, X)["main_kwh"] == pytest.approx(10_000)  # > 1.5x -> design speed


def test_slow_ship_uses_manoeuvring_power():
    r = voyage_fuel([4], [2], 1.0, SHIP, X)
    assert r["aux_t"] == pytest.approx(800 * 2 * 185 / 1e6)
    assert r["boiler_t"] == pytest.approx(100 * 2 * 320 / 1e6)


@pytest.mark.parametrize("ship_type, length, beam, low, high", [
    ("Bulk carrier", 229, 32, 70_000, 85_000),       # Panamax
    ("Oil tanker", 244, 42, 95_000, 120_000),        # Aframax
    ("Container ship", 134, 22, 650, 1_000),         # feeder, TEU
    ("Container ship", 400, 59, 17_000, 21_000),     # largest class, TEU
])
def test_size_lands_in_the_known_ship_class(ship_type, length, beam, low, high):
    assert low <= estimate_size(ship_type, length, beam)["capacity"] <= high


def test_distance_of_known_track():
    # one degree of latitude on a 6371.0088 km sphere: 111.195 km = 60.040 nm
    assert haversine_nm(55, 11, 56, 11) == pytest.approx(60.040, abs=0.001)


def test_single_point_and_zero_speed_burn_no_propulsion_fuel():
    one = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01"]), "sog": [12.0]})
    assert voyage_fuel(*segments(one), 1.0, SHIP, X)["fuel_t"] == 0
    assert voyage_fuel([0], [1], 1.0, SHIP, X)["main_t"] == 0


def test_clean_drops_duplicates_and_impossible_jumps():
    raw = pd.DataFrame({
        "# Timestamp": ["16/12/2026 10:00:00", "16/12/2026 10:00:00", "16/12/2026 10:01:00", "16/12/2026 10:02:00"],
        "MMSI": 1, "Latitude": [55.0, 55.0, 57.0, 55.005], "Longitude": 11.0, "SOG": 10.0,
        "IMO": 1, "Name": "A", "Width": 20, "Length": 120, "Draught": 6})
    assert clean(raw.rename(columns=COLUMNS)).lat.tolist() == [55.0, 55.005]  # 57.0 would need 7200 kn


def test_engine_is_interpolated_between_size_classes():
    # a 134 x 22 m feeder lies between the averages of the two smallest classes (5077 and 12083 kW)
    spec = ship_spec("Container ship", 134, 22)
    assert 5077 < spec["power"] < 12083 and 16.0 < spec["speed"] < 19.0
    # no jump at a class edge: one metre of length must not change the engine by much
    powers = [ship_spec("Container ship", length, 25)["power"] for length in range(140, 160)]
    assert max(b / a for a, b in zip(powers, powers[1:])) < 1.1


def test_ferry_uses_its_gross_tonnage_and_old_engines_burn_more():
    assert ship_spec("Ro-pax ship", 170, 27, tonnage=24_000)["power"] == 28_255
    new, old = (voyage_fuel([12], [1], 1.0, SHIP | {"era": e})["main_t"] for e in (2, 1))
    assert old / new == pytest.approx(180 / 170)  # mean of 175 and 185 against mean of 165 and 175


def test_simulation_by_hand():
    group = {"factor": 1.2, "deviation": [1.0]}
    fuel, co2 = simulate(10, 2, SHIP | {"weather": 0.9}, group, only="ship")
    assert np.allclose(fuel, 1.2 * 12) and np.allclose(co2, 1.2 * 12 * 3.206)


def test_simulation_is_reproducible_and_covers_the_measured_spread():
    group = {"factor": 1.0, "deviation": [0.8, 1.0, 1.25]}
    a, b = (simulate(10, 2, SHIP | {"weather": 0.867}, group)[0] for _ in range(2))
    assert np.array_equal(a, b)
    low, high = np.percentile(a, [5, 95])
    assert low < 0.85 * 12 and high > 1.2 * 12


def test_ten_percent_faster_by_hand():
    # main engine only: 0.8^3 = 0.512 load, 0.88^3 = 0.681472 load; the trip takes 1/1.1 of the time
    spec = SHIP | {"aux": [0, 0], "boiler": [0, 0], "fuel": None}
    r = 0.917  # fouling alone, as weather is 1.0 here
    slow, fast = 0.512 / r, 0.681472 / r
    expected = fast * load_correction(fast) / (slow * load_correction(slow)) / 1.1 - 1
    assert leverage(1.0, spec)["Sailing speed, same distance"] == pytest.approx(expected * 100)
