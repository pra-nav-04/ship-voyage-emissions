# Ship Voyage Emissions Estimator

Estimates the climate impact of real journeys from public position data,
and explains every number in reports for readers without a technical background.

- **Part 1, ships:** fuel and CO2 of voyages in Danish waters, from ship-position (AIS) data.
- **[Part 2, flights](#part-2-flights):** CO2 and contrail warming of flights from Paris, from aircraft-position (ADS-B) data.

**Stack:** Python, Pandas, PostGIS, Plotly, pytest. Optional extras: FastAPI for a local dashboard, scikit-learn for a model comparison, OpenAP and pycontrails for the flight part.

![Estimated against reported fuel, for ships left out of their own correction](docs/check.png)

## Run it

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
docker compose up -d --wait
uv run sve run
```

The first run builds a ship register from the EU and Wikidata. If Wikidata is busy, it waits and tries again for up to 10 minutes. Then it downloads 14 days of positions (about 8 GB), keeps only the filtered rows, and builds the report.
Each raw file is deleted once it is filtered. Finished days are reused, so a stopped run continues where it was.

```bash
uv run sve run --start 2026-12-01 --days 20   # another period
uv run sve registers                          # refresh the ship register
uv run --extra flights sve flights            # part 2: Paris departures of 2026-12-15; other days with --day
uv run --extra app sve serve                  # dashboard and API on http://127.0.0.1:8000
uv run --extra ml python -m sve.learn         # compare the simple model with gradient boosting
uv run --all-extras pytest                    # tests, including the whole pipeline on an invented day
```

The flight part needs no database, account or key. Its first run reads about 3.5 GB of flight data and 8.5 GB of weather as a stream and keeps only what it needs.
Weather for a day appears about a week later. The report is `report/flights.html`; its map needs internet for the coastlines.
Both reports link to each other, and the dashboard links to the flight report.

`notebooks/02_one_flight.ipynb` works out one flight step by step after `sve flights`. `notebooks/01_one_voyage.ipynb` walks through one voyage with pandas only. It uses a voyage that `sve run` saves for it.

| Setting | Default |
| --- | --- |
| `SVE_DB` | the PostGIS container from `docker-compose.yml` |
| `SVE_DATA_DIR` | `data/` |
| `SVE_REPORT_DIR` | `report/` |

If something is wrong with the input, the run stops with a message that says what to do, and the previous database content stays.
It checks for incomplete downloads, days with missing hours or unusual numbers of positions, missing results,
and whether speed × time matches the distance on the map.

## Part 1: ships

### Results

<!-- results: written by the pipeline -->
Traffic in Danish waters, 7 to 20 December 2026.

- **1,985 complete voyages** (1,918 by ferries, 67 by cargo ships) by 82 ships: 53,512 nautical miles, 19,556 t CO2.
- 693 transits and 1,112 partial voyages are reported separately (123,842 t CO2).
- **Check on 674 ships that had no part in their own correction:** typical estimate 1.02 times the reported fuel (published method alone: 0.87). 90% of ships are within 30%, and the reported fuel lies inside the likely range for 88%.
- 3.0% of all distance was sailed out of radio range and filled in with a straight line.
- Typical likely range of one voyage: about ±31% for cargo ships and ±45% for ferries. Largest source: this ship differs from similar ships (±24% on its own).
- A 10% higher sailing speed over the same distance changes CO2 by +15%; a 10% higher design speed by -19%; 10% more engine power by +9%.
- What if every complete voyage had been 10% slower? 12% less CO2, and a typical delay of 5 minutes.
- 89% of the CO2 of complete voyages was emitted within 12 nautical miles of a coast.
- The study's rule of no main-engine fuel below 7% load leaves out 0.6% of all CO2.

| Ship type | Complete voyages | CO2, t | Ships checked | Published method ÷ reported | Correction | Corrected ÷ reported | Reported fuel inside likely range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bulk carrier | 14 | 481 | 230 | 0.83 | per ship | 1.01 | 87% |
| Chemical tanker | 13 | 205 | 112 | 0.93 | per ship | 1.01 | 92% |
| Container ship | 27 | 1,068 | 174 | 0.83 | per ship | 1.03 | 90% |
| Oil tanker | 13 | 422 | 100 | 0.81 | per ship | 1.07 | 83% |
| Ro-pax ferry | 1,918 | 17,380 | 58 | 1.13 | per group | 1.00 | 84% |
<!-- end results -->

![CO2 saved by sailing slower](docs/what_if.png)

The pipeline writes `report/report.html`, one file that works offline, and `report/voyages.csv` with every voyage.
Neither is in this repository, because they contain extracts of ship data.

### How it works

1. **Get positions** (`ais.py`). Download a day, keep one report per ship and minute, drop positions that would need more than 50 knots.
2. **Load** (`load.py`). Rebuild the PostGIS tables in one transaction.
3. **Split into voyages** (`sql/03_split_voyages.sql`). A voyage ends at a stop (under 0.5 kn for 30 minutes, 5 for ferries) or a gap in reports (60 minutes). A silent ship that clearly kept sailing, or stayed moored, is not cut. `ST_MakeLine` builds the track, `ST_Length` on `geography` measures it. Only voyages from one stop to the next count as complete. A stop can be a port or an anchorage, such as the one off Skagen.
4. **Estimate the ship** (`emissions.py`). Length and beam give the size through published formulas; ferries use their gross tonnage. The size gives the average engine power and design speed.
5. **Published method** (`emissions.py`), minute by minute:

   ```
   engine load = (draught / design draught)^0.66 × (speed / design speed)^3 ÷ (weather × fouling efficiency)
   fuel        = load × installed power × hours × fuel per kWh   + auxiliary engines + boilers
   ```
6. **Correction** (`learn.py`, `calibrate.py`). The published method runs low for some ship types. A small regression, learned from every reporting ship with a known size and build year, predicts the fuel per mile of a ship at its usual speed. That sets the *level*. How fuel changes with *speed* still comes from the physics. Where the regression did not beat a simple factor per group of similar ships, the simple factor is used. `CO2 = corrected fuel × 3.206`.
7. **Weather** (`weather.py`). Wind and current of the day, with Kwon's published formula. It is shown for single voyages, and how much it varies between voyages goes into the likely range.
8. **Likely range** (`uncertainty.py`). 2,000 random draws of the measured ship-to-ship scatter, the calculated weather effect and the fuel type.
9. **What if** (`whatif.py`). The same voyage at another speed: CO2 saved and time lost.
10. **Report** (`report.py`), **dashboard and API** (`app.py`, only on your computer).

The published method is the bottom-up approach of the **Fourth IMO Greenhouse Gas Study 2020**. Every constant is in
[`factors.yaml`](factors.yaml) with document, table and page. The corrections are in `calibration.json`.

#### Is it fair to correct with the same reports used for the check?

Not if the same ship is used for both. So the ships are cut into five parts, and each part is judged with a correction learned from the other four.
For voyages, the learned correction also leaves out the ship's own report. The group factor (ferries, and ships without a known size or build year) does not:
it is the median of the whole group, with the ship in it.

#### Why such a simple model?

Linear regression in logarithms, compared with gradient boosting on the same left-out ships. Boosting was similar overall and slightly better for container ships and oil tankers. I chose the simple model on purpose, because it can be explained in one line:
fuel per mile grows with size and speed and falls with younger ships.

### Data

| Data | Source | Why |
| --- | --- | --- |
| Ship positions | [Danish Maritime Authority](http://aisdata.ais.dk/) | Free daily files, dense coverage, and they include length, beam and draught |
| Ship type, reported fuel | [EU MRV register](https://mrv.emsa.europa.eu/), 2025 | AIS says only "cargo" or "tanker". MRV separates container ships from bulk carriers, and its reported fuel is what the correction learns from |
| Gross tonnage, build year | [Wikidata](https://www.wikidata.org/) (CC0) | Ferry size classes are in gross tonnage, which AIS does not send. The year decides the engine generation |
| Wind and currents | [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) | Free for non-commercial use, no account. If it does not answer, an assumed spread is used |
| Coastlines | [Natural Earth](https://www.naturalearthdata.com/) 1:10m, v5.1.2 | 12-nautical-mile zone and map background |

`reference/ships.csv` is built on the first run and then stays fixed, so results can be repeated. It is not in this repository: the EU data is free to use, but I found no clear permission to republish it.

### Limitations

- **The correction does not explain the bias.** It learns what similar ships report. It does not say which part of the published method is wrong.
- **Oil tankers still come out a little high**, and the factor for ferries under 20,000 gross tonnage rests on 15 ships.
- **For a ship that reports to the EU, its own report would be the best guide.** The learned model leaves it out on purpose, to stay testable and to work for ships that do not report.
- **Reported fuel is a yearly average.** The check compares ships at their average speed. No public source gives the real fuel of a single voyage, so single voyages cannot be checked.
- **Some values are assumptions**, marked `assumption: true` in `factors.yaml`: the share of ships burning HFO with a scrubber, how full a hull is (weather only), the largest speed loss in a storm, and a weather spread that is used only without weather data.
- **The weather of the day cannot be checked.** Reports are yearly averages. So the headline uses average weather, and the figure with the wind and current of the day is shown next to it. The formula was made for the open sea, so it probably overstates the effect in sheltered waters. For ferries the weather part of the range also depends on an assumed limit (`max_speed_loss`): roughly ±24% with a limit of 15%, ±41% with 30% or more. For cargo ships it changes little.
- **"What if" is about one ship on one route.** It ignores schedules, port slots, and engines that run badly at low load.
- **Slow sailing.** The study counts no main-engine fuel below 7% load. The results above show how much that leaves out.
- **Danish waters only.** A ship that leaves radio coverage cannot be followed. Those voyages are listed as transits or partial and are not in the headline numbers.
- **Ships covered:** container ships, bulk carriers, oil tankers, chemical tankers and ro-pax ferries in the EU MRV register, mostly above 5,000 gross tonnage. Left out: ships burning mostly LNG, methanol or biofuel, two battery ferries, high-speed ferries, and ferries without a known gross tonnage.
- **Shore power and hybrid batteries are invisible.** The correction covers them only on average.
- **Cargo is unknown.** Efficiency is per tonne of *capacity*, not per tonne carried.
- **Size estimate.** The overall-length formula was fitted on container ships and is used for all cargo types. A ship that sends no draught is treated as fully loaded. The tanker formulas skip 170,000 to 250,000 dwt. The measured scatter includes these errors.
- **Operating modes are simplified.** The study also uses distance to port and coast to choose auxiliary power. Here only speed decides.
- **The 12-mile zone is a simple buffer** around the coast, not the legal baseline. Reporting rules also split domestic from international emissions by the ports of a voyage, not by where the ship is.
- **DTU formulas were read from copies of the reports on Scribd**, because the original site was not reachable. One misprint was corrected; see `factors.yaml`.

## Part 2: flights

The same question for aircraft: real flights from Paris, with their **CO2** and the warming by their **contrails**.
What carries over from ships: positions become trips, a physical model gives the fuel, constants are cited, and every estimate has a likely range.
What is new: weight, height and wind matter, and CO2 is not the whole story.

![CO2 and contrail warming side by side over 20, 100 and 500 years](docs/flights_horizons.png)

### Flight results

<!-- flight results: written by the pipeline -->
208 flights from Paris on 15 December 2026, 188,983 km.

- **CO2 from fuel: 1,900 t** (likely 1,683 to 2,084).
- **Contrail warming, as CO2:** 1,506 t over 20 years (likely 592 to 2,670); 409 t over 100 years (likely 161 to 725); 117 t over 500 years (likely 46 to 207).
- 49 flights left lasting contrails. 9 flights cause 80% of the contrail warming. On 14 flights contrails cooled slightly.
- Moving the cruise of the flights with warming contrails: -4,000 ft changes contrail warming by +140% and CO2 by +10.1 t; -2,000 ft changes contrail warming by +43% and CO2 by +3.8 t; +2,000 ft changes contrail warming by -58% and CO2 by -0.1 t.
- Two independent fuel models: OpenAP / Poll-Schumann is 1.09 at the median, 0.79 to 1.14 for nine in ten flights.
- Left out because a fuel model does not cover the aircraft: A318 (7), A21N (18), E145 (2), GLF6 (1).
<!-- end flight results -->

![A few flights cause most of the contrail warming](docs/flights_share.png)

### How the flight part works

1. **Flights** (`flights/archive.py`, `flights/tracks.py`). Read one day of the adsb.lol archive, keep aircraft that were low near Paris, cut their tracks into flights, and keep complete ones, one point per minute.
2. **Weather** (`flights/weather.py`). ERA5 wind, temperature and moisture for Europe, hour by hour.
3. **Fuel** (`flights/fuel.py`). Airspeed is ground speed minus wind. The weight is estimated from filled seats, reserves and trip fuel. Two independent models, OpenAP and Poll-Schumann, calculate the fuel. The estimate is the middle. `CO2 = fuel × 3.16`.
4. **Contrails** (`flights/contrails.py`). CoCiP follows each contrail for up to 6 hours and adds up the heat it traps and the sunlight it reflects.
5. **Comparison.** `CO2 equivalent = contrail energy × 0.42 ÷ (earth's surface × seconds per year × AGWP of CO2)` for 20, 100 and 500 years.
6. **Ranges** (`flights/estimate.py`). Random draws of filled seats, fuel model error, moisture corrections and contrail model settings give a 5th to 95th percentile range.
7. **What if** (`flights/estimate.py`). The cruise of flights with warming contrails is moved up or down and everything is calculated again.

Constants are in [`factors_flights.yaml`](factors_flights.yaml) with their sources. Other constants are inside OpenAP and pycontrails.

### Flight data

| Data | Source | Terms |
| --- | --- | --- |
| Flight tracks | [adsb.lol](https://github.com/adsblol/globe_history_2026) | ODbL 1.0 |
| Weather | [ERA5](https://doi.org/10.24381/cds.adbb2d47) through [Google's public copy](https://github.com/google-research/arco-era5) | contains modified Copernicus Climate Change Service information |
| Aircraft data, airports | [OpenAP](https://github.com/junzis/openap) | LGPL 3.0 |
| Contrail and second fuel model | [pycontrails](https://github.com/contrailcirrus/pycontrails) | Apache 2.0 |

### Flight limitations

- **One day, one city, Europe only.** Contrails depend on the weather of the day. This is not a typical day and not an average. Long-haul flights are missing.
- **No measured fuel.** Airlines do not publish it per flight. Two models that agree can still both be wrong. For the A320neo they clearly disagree.
- **Moisture at cruise height is uncertain** in every weather model. It is the largest reason for the wide contrail range.
- **The contrail range is still too narrow.** It leaves out how strongly contrail heat warms the ground (one published value, 0.42, is used), and errors that all contrail models share.
- **The choice of years decides the comparison.** Contrails last hours, CO2 centuries. No horizon is the right one, so three are shown.
- **Weight is estimated.** Belly cargo is ignored. The spread of filled seats is my assumption, marked in `factors.yaml`.
- **"What if" gives best estimates without a range.** It also assumes a perfect forecast, free airspace and unchanged ground speed.
- **Not included:** nitrogen oxides, water vapour, soot in clouds, contrails after 6 hours, and flights whose aircraft type one of the models does not know.
