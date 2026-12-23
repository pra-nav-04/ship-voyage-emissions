-- One row per voyage, for the API and the dashboard.
DROP TABLE IF EXISTS results;
CREATE TABLE results (
    voyage_id integer PRIMARY KEY, mmsi bigint, imo integer, name text, ship_type text, kind text,
    start_reason text, end_reason text, started timestamp, ended timestamp,
    distance_nm float, bridged_nm float, hours float, mean_speed float,
    length float, beam float, tonnage float, built float, capacity float, design_speed float,
    voyage_draught_ratio float, factor float, method text,
    published_fuel_t float, fuel_t float, fuel_low float, fuel_high float,
    co2_t float, co2_low float, co2_high float, national_share float, weather_effect float
);
