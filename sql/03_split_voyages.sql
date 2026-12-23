-- Split each ship's track into voyages.
--   complete = from one stop to the next
--   transit  = came into radio coverage and left it again without stopping
--   partial  = one end is missing, or the data window cuts it off
--
-- A voyage ends at a stop (slower than stop_kn for at least stop_minutes)
-- or at a gap (no report for more than gap_minutes), with two exceptions:
--   * the ship kept sailing: fast at both ends of the gap, and the distance covered
--     is what that speed gives in that time;
--   * the ship stayed put: still at both ends of the gap, and in the same place.
-- Ferries turn around quickly and sail short routes, so they get their own limits.
-- Parameters: stop_kn, gap_minutes, bridge_hours, stop_minutes, min_distance_nm,
--             ferry_stop_minutes, ferry_min_distance_nm.

DROP TABLE IF EXISTS voyages, voyage_points;

CREATE TABLE voyage_points AS
WITH pairs AS (          -- put each report next to the one before it
    SELECT mmsi, ts, sog, ship_type = 'Ro-pax ship' AS ferry,
           lag(sog) OVER w AS sog_before,
           extract(epoch FROM ts - lag(ts) OVER w)::float / 3600 AS hours,
           CASE WHEN ts - lag(ts) OVER w > make_interval(mins => %(gap_minutes)s)
                THEN ST_Distance(geog, lag(geog) OVER w) / 1852 END AS gap_nm  -- NULL if there is no gap
    FROM positions JOIN ships USING (mmsi)
    WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
), steps AS (
    SELECT mmsi, ts, hours, gap_nm,
           sog < %(stop_kn)s AS slow, sog_before < %(stop_kn)s AS was_slow,
           CASE WHEN ferry THEN %(ferry_stop_minutes)s ELSE %(stop_minutes)s END AS stop_minutes,
           gap_nm IS NOT NULL
               AND NOT (least(sog, sog_before) > 5 AND hours <= %(bridge_hours)s
                        AND gap_nm / hours / ((sog + sog_before) / 2) BETWEEN 0.8 AND 1.15)
               AND NOT (greatest(sog, sog_before) < %(stop_kn)s AND gap_nm < 1) AS after_gap
    FROM pairs
), runs AS (             -- number the runs of 'all slow' or 'all moving' reports
    SELECT *, count(*) FILTER (WHERE was_slow IS NULL OR slow <> was_slow OR after_gap)
                  OVER (PARTITION BY mmsi ORDER BY ts) AS run
    FROM steps
), stops AS (            -- a slow run is a stop only if it lasts long enough
    SELECT *, slow AND max(ts) OVER r - min(ts) OVER r
                  >= make_interval(mins => stop_minutes) AS stopped
    FROM runs
    WINDOW r AS (PARTITION BY mmsi, run)
), period AS (           -- a ship first heard later than this came in from outside the coverage
    SELECT min(ts) + make_interval(mins => %(gap_minutes)s) AS opening,
           max(ts) - make_interval(mins => %(gap_minutes)s) AS closing
    FROM positions
), breaks AS (           -- a new voyage starts after a stop, after a gap, or at the first report
    SELECT mmsi, ts, stopped, CASE WHEN NOT after_gap THEN gap_nm END AS bridged_nm,
           CASE WHEN after_gap THEN 'gap'
                WHEN lag(stopped) OVER w THEN 'stop'
                WHEN lag(ts) OVER w IS NULL THEN
                    CASE WHEN ts <= opening THEN 'data edge' ELSE 'gap' END END AS start_reason,
           CASE WHEN lead(after_gap) OVER w THEN 'gap'
                WHEN lead(stopped) OVER w THEN 'stop'
                WHEN lead(ts) OVER w IS NULL THEN
                    CASE WHEN ts >= closing THEN 'data edge' ELSE 'gap' END END AS end_reason
    FROM stops CROSS JOIN period
    WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
)
SELECT mmsi, ts, start_reason, end_reason, bridged_nm,
       count(start_reason) OVER (PARTITION BY mmsi ORDER BY ts) AS voyage_no
FROM breaks
WHERE NOT stopped;

CREATE TABLE voyages AS
SELECT row_number() OVER (ORDER BY v.mmsi, voyage_no)::int AS voyage_id,
       v.mmsi, voyage_no,
       min(v.ts) AS started, max(v.ts) AS ended, count(*)::int AS reports,
       max(start_reason) AS start_reason, max(end_reason) AS end_reason,
       CASE WHEN max(start_reason) = 'stop' AND max(end_reason) = 'stop' THEN 'complete'
            WHEN max(start_reason) = 'gap' AND max(end_reason) = 'gap' THEN 'transit'
            ELSE 'partial' END AS kind,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY p.draught) AS draught,
       ST_MakeLine(p.geog::geometry ORDER BY v.ts)::geography AS track,
       ST_Length(ST_MakeLine(p.geog::geometry ORDER BY v.ts)::geography) / 1852 AS distance_nm,
       coalesce(sum(bridged_nm), 0) AS bridged_nm      -- part of the distance sailed out of radio range
FROM voyage_points v JOIN positions p USING (mmsi, ts)
GROUP BY v.mmsi, voyage_no
HAVING count(*) > 1;

DELETE FROM voyages v USING ships s
WHERE s.mmsi = v.mmsi
  AND distance_nm < CASE WHEN s.ship_type = 'Ro-pax ship' THEN %(ferry_min_distance_nm)s
                         ELSE %(min_distance_nm)s END;
ALTER TABLE voyages ADD PRIMARY KEY (voyage_id);
CREATE INDEX voyages_track ON voyages USING gist (track);
