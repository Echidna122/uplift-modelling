-- src.prepare binds the benchmark view to the candidate Parquet file.
-- For a standalone query, first run the following statement in DuckDB.
-- CREATE VIEW benchmark AS SELECT * FROM read_parquet('data/benchmark.parquet');
-- Assignment is the experiment arm. Exposure and visit are diagnostic only.
SELECT split, treatment, count(*) AS users,
       sum(conversion)::BIGINT AS conversions,
       avg(conversion) AS conversion_rate,
       avg(visit) AS visit_rate, avg(exposure) AS exposure_rate,
       count(*) FILTER (WHERE treatment NOT IN (0,1) OR conversion NOT IN (0,1)
           OR exposure NOT IN (0,1) OR visit NOT IN (0,1)
           OR treatment IS NULL OR conversion IS NULL
           OR visit IS NULL OR exposure IS NULL) AS invalid
FROM benchmark
GROUP BY split, treatment
ORDER BY split, treatment;
