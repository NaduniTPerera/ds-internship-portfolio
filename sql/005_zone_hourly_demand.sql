-- =====================================================================
-- 005_zone_hourly_demand.sql - hourly pickups for the 20 busiest zones,
-- Jan-Jun 2024 (Day 5 forecasting). Rebuilt from scratch every run.
--
-- * Only real trips are counted (Day 2 cleaning rules): distance > 0, no
--   negative fare/total (refunds), dropoff after pickup, duration < 6 h.
-- * FULL HOUR GRID: every zone x every hour exists. Hours with no pickups
--   are 0, not missing, so lags like "same hour last week" always point at
--   the right row.
-- Run: docker exec -i nyc_taxi_pg psql -U postgres -d nyc_taxi < sql/005_zone_hourly_demand.sql
-- =====================================================================

DROP TABLE IF EXISTS zone_hourly_demand;

CREATE TABLE zone_hourly_demand AS
WITH valid_trips AS (
    SELECT pu_location_id, date_trunc('hour', pickup_datetime) AS hour_ts
    FROM fact_trips
    WHERE trip_distance > 0
      AND fare_amount >= 0
      AND total_amount >= 0
      AND dropoff_datetime > pickup_datetime
      AND dropoff_datetime - pickup_datetime < INTERVAL '6 hours'
),
top_zones AS (
    SELECT pu_location_id AS zone_id, COUNT(*) AS total_pickups
    FROM valid_trips
    GROUP BY pu_location_id
    ORDER BY total_pickups DESC
    LIMIT 20
),
hour_grid AS (
    SELECT generate_series('2024-01-01 00:00'::TIMESTAMP,
                           '2024-06-30 23:00'::TIMESTAMP,
                           INTERVAL '1 hour') AS hour_ts
),
counts AS (
    SELECT v.pu_location_id AS zone_id, v.hour_ts, COUNT(*) AS pickups
    FROM valid_trips v
    JOIN top_zones t ON t.zone_id = v.pu_location_id
    GROUP BY v.pu_location_id, v.hour_ts
)
SELECT
    t.zone_id,
    z.zone,
    z.borough,
    g.hour_ts,
    COALESCE(c.pickups, 0)::INTEGER AS pickups      -- no trips in that hour -> 0
FROM top_zones t
CROSS JOIN hour_grid g
JOIN dim_zone z ON z.location_id = t.zone_id
LEFT JOIN counts c ON c.zone_id = t.zone_id AND c.hour_ts = g.hour_ts;

ALTER TABLE zone_hourly_demand ADD PRIMARY KEY (zone_id, hour_ts);
