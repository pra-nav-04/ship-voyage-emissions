-- 12-nautical-mile territorial sea, built as a buffer around each country.
-- Land is cut to the area of the data and split into small pieces first, because
-- buffering and testing against a few small polygons is much faster than one huge one.
CREATE TABLE territorial_waters AS
WITH area AS (
    SELECT ST_Expand(ST_SetSRID(ST_Extent(geog::geometry)::geometry, 4326), 1) AS box FROM positions
), pieces AS (
    SELECT c.name, ST_Subdivide(ST_Intersection(c.geom, a.box), 128) AS geom
    FROM countries c JOIN area a ON c.geom && a.box
)
SELECT name, ST_Buffer(geom::geography, 12 * 1852)::geometry(Polygon, 4326) AS geom
FROM pieces
WHERE ST_Dimension(geom) = 2;

CREATE INDEX territorial_waters_geom ON territorial_waters USING gist (geom);
ANALYZE territorial_waters;

-- National or not decides where CO2 is counted. Where two countries' zones overlap it is national either way.

UPDATE positions p
SET national = EXISTS (
    SELECT 1 FROM territorial_waters t WHERE ST_Intersects(t.geom, p.geog::geometry)
);
ANALYZE positions;
