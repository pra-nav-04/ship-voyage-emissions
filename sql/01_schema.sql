CREATE EXTENSION IF NOT EXISTS postgis;
DROP TABLE IF EXISTS voyages, voyage_points, territorial_waters, countries, positions, ships CASCADE;

CREATE TABLE ships (
    mmsi         bigint PRIMARY KEY,
    imo          integer UNIQUE NOT NULL,
    name         text,
    length       real NOT NULL,      -- metres, from AIS
    beam         real NOT NULL,      -- metres, from AIS
    ship_type    text NOT NULL,      -- from the EU MRV register
    tonnage      real,               -- gross tonnage, from Wikidata
    built        integer,            -- year, from Wikidata
    reported_kg_per_nm real,         -- fuel per mile at sea, reported to the EU
    reported_speed     real          -- knots, average behind that figure
);

CREATE TABLE positions (
    mmsi     bigint NOT NULL REFERENCES ships,
    ts       timestamp NOT NULL,     -- UTC
    sog      real NOT NULL,          -- speed over ground, knots
    draught  real,                   -- metres
    geog     geography(Point, 4326) NOT NULL,
    national boolean,                -- within 12 nm of a coast, see 02
    PRIMARY KEY (mmsi, ts)
);

CREATE TABLE countries (name text, geom geometry(MultiPolygon, 4326));
