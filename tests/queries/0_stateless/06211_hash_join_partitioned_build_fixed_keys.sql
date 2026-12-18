SET join_algorithm = 'hash', hash_join_layout = 'parallel', parallel_hash_join_threshold = 0;
SET query_plan_join_swap_table = 'false', enable_join_runtime_filters = 0;
SET max_threads = 8, max_block_size = 4096, min_joined_block_size_rows = 0, min_joined_block_size_bytes = 0;

-- Each clause builds a separate fixed table. Both matches of every row must survive the change of clause.
SELECT count(), sum(r.v)
FROM (SELECT toUInt8(number) AS a, toUInt8(number + 1) AS b FROM numbers(256)) AS l
ALL INNER JOIN
(
    SELECT toUInt8(number) AS a, toUInt8(number + 3) AS b, number AS v FROM numbers_mt(131072)
) AS r ON l.a = r.a OR l.b = r.b;

-- Some rows match both clauses. A right row that matches the same left row twice contributes only once.
SELECT count(), sum(r.v)
FROM (SELECT toUInt16(number) AS a, toUInt16(number + 1) AS b FROM numbers(65536)) AS l
ALL INNER JOIN
(
    SELECT toUInt16(number) AS a, toUInt16(number + 1 + number % 2) AS b, number AS v FROM numbers_mt(131072)
) AS r ON l.a = r.a OR l.b = r.b;
