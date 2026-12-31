-- A single CSV reader guarantees stable row numbering. The split hash uses
-- only row position, never features, assignment, exposure or outcomes.
COPY (
    SELECT * EXCLUDE (rn),
           CASE WHEN hash(rn + 2026) % 10 < 6 THEN 'train'
                WHEN hash(rn + 2026) % 10 < 8 THEN 'validation'
                ELSE 'test' END AS split
    FROM (
        SELECT row_number() OVER () AS rn,
               f0::FLOAT AS f0,
               f1::FLOAT AS f1,
               f2::FLOAT AS f2,
               f3::FLOAT AS f3,
               f4::FLOAT AS f4,
               f5::FLOAT AS f5,
               f6::FLOAT AS f6,
               f7::FLOAT AS f7,
               f8::FLOAT AS f8,
               f9::FLOAT AS f9,
               f10::FLOAT AS f10,
               f11::FLOAT AS f11,
               treatment::UTINYINT AS treatment,
               conversion::UTINYINT AS conversion,
               visit::UTINYINT AS visit, exposure::UTINYINT AS exposure
        FROM read_csv('data/raw/criteo.csv.gz', header=true, parallel=false,
                      auto_detect=false, delim=',', max_line_size=4096,
                      buffer_size=2097152, compression='gzip',
                      columns={'f0':'FLOAT', 'f1':'FLOAT', 'f2':'FLOAT', 'f3':'FLOAT', 'f4':'FLOAT', 'f5':'FLOAT', 'f6':'FLOAT', 'f7':'FLOAT', 'f8':'FLOAT', 'f9':'FLOAT', 'f10':'FLOAT', 'f11':'FLOAT',
                               'treatment':'UTINYINT', 'conversion':'UTINYINT',
                               'visit':'UTINYINT','exposure':'UTINYINT'})
    )
) TO 'data/benchmark.tmp' (FORMAT PARQUET, COMPRESSION ZSTD);
