-- Smoke test for the schema created by migration 0001.
-- Everything runs in one transaction that is rolled back, so it leaves no data behind.
--
-- Run (PowerShell):
--   Get-Content scripts\verify_schema.sql | docker compose exec -T db psql -U jobpilot -d jobpilot

\set ON_ERROR_STOP on
BEGIN;

-- Fixtures ------------------------------------------------------------------
INSERT INTO users (email, full_name) VALUES ('Asha@Example.com', 'Asha Test');
INSERT INTO profiles (user_id, preferred_work_modes)
SELECT id, ARRAY['remote', 'hybrid'] FROM users WHERE email = 'Asha@Example.com';
INSERT INTO companies (name, industry) VALUES ('Acme Test Co', 'Testing');
INSERT INTO jobs (external_id, company_id, title, description, location_city, location_country,
                  work_mode, employment_type, experience_level, min_experience_years,
                  max_experience_years, salary_min, salary_max, salary_currency, posted_at)
SELECT 'SMOKE-1', id, 'Senior Python Backend Engineer',
       'Build FastAPI services on PostgreSQL and Kafka for our payments platform.',
       'Bengaluru', 'India', 'hybrid', 'full_time', 'senior', 5, 9, 4000000, 6000000, 'INR', now()
FROM companies WHERE name = 'Acme Test Co';
INSERT INTO saved_jobs (user_id, job_id)
SELECT u.id, j.id FROM users u, jobs j WHERE u.email = 'Asha@Example.com' AND j.external_id = 'SMOKE-1';
INSERT INTO conversations (user_id) SELECT id FROM users WHERE email = 'Asha@Example.com';
INSERT INTO messages (conversation_id, role, content) SELECT id, 'user', 'find me python jobs' FROM conversations;

-- 1. Postgres computed search_vector itself; title lexemes carry weight A, description C.
SELECT title, search_vector FROM jobs WHERE external_id = 'SMOKE-1';

-- 2. Ranked full-text query. websearch_to_tsquery accepts what users type ("python -java", quotes).
SELECT title, round(ts_rank_cd(search_vector, q)::numeric, 3) AS rank
FROM jobs, websearch_to_tsquery('english', 'python backend') AS q
WHERE search_vector @@ q;

-- 3. Each index can serve the query it was built for. With one row in the table every
--    plan costs almost nothing, so sequential and bitmap scans are switched off to show
--    the index paths exist; on real data volumes the planner chooses them on its own.
SET LOCAL enable_seqscan = off;
EXPLAIN (COSTS OFF) SELECT id FROM jobs WHERE search_vector @@ websearch_to_tsquery('english', 'python');
EXPLAIN (COSTS OFF) SELECT id FROM jobs WHERE lower(location_city) = 'bengaluru';
EXPLAIN (COSTS OFF) SELECT id FROM jobs WHERE salary_currency = 'INR' AND salary_max >= 3000000;
SET LOCAL enable_bitmapscan = off;
-- Ordered reads: the index returns rows already sorted, so there is no Sort node and LIMIT stops early.
EXPLAIN (COSTS OFF) SELECT id FROM jobs WHERE is_active ORDER BY posted_at DESC LIMIT 10;
EXPLAIN (COSTS OFF)
  SELECT id FROM messages
  WHERE conversation_id = '00000000-0000-0000-0000-000000000001'::uuid
  ORDER BY id DESC LIMIT 10;
RESET enable_seqscan;
RESET enable_bitmapscan;

-- 4. Constraints reject bad data. Each attempt runs in its own sub-transaction
--    (the BEGIN/EXCEPTION block), so the outer transaction survives the error.
DO $$
DECLARE
  statement text;
BEGIN
  FOREACH statement IN ARRAY ARRAY[
    $q$UPDATE jobs SET work_mode = 'sometimes' WHERE external_id = 'SMOKE-1'$q$,
    $q$UPDATE jobs SET salary_max = 1 WHERE external_id = 'SMOKE-1'$q$,
    $q$UPDATE jobs SET salary_currency = 'inr' WHERE external_id = 'SMOKE-1'$q$,
    $q$UPDATE jobs SET salary_currency = NULL WHERE external_id = 'SMOKE-1'$q$,
    $q$UPDATE jobs SET max_experience_years = 1 WHERE external_id = 'SMOKE-1'$q$,
    $q$INSERT INTO users (email) VALUES ('asha@example.COM')$q$,
    $q$INSERT INTO companies (name) VALUES ('ACME TEST CO')$q$,
    $q$UPDATE profiles SET preferred_work_modes = ARRAY['beach']$q$,
    $q$INSERT INTO messages (conversation_id, role, content) SELECT id, 'system', 'x' FROM conversations$q$,
    $q$DELETE FROM companies WHERE name = 'Acme Test Co'$q$
  ] LOOP
    BEGIN
      EXECUTE statement;
      RAISE EXCEPTION 'NOT REJECTED: %', statement;
    EXCEPTION WHEN check_violation OR unique_violation OR foreign_key_violation THEN
      RAISE NOTICE 'rejected as expected [%]: %', SQLSTATE, left(statement, 70);
    END;
  END LOOP;
END $$;

-- 5. Deleting a user cascades to their profile, saved jobs, conversations and messages.
DELETE FROM users WHERE email = 'Asha@Example.com';
SELECT
  (SELECT count(*) FROM profiles)      AS profiles,
  (SELECT count(*) FROM saved_jobs)    AS saved_jobs,
  (SELECT count(*) FROM conversations) AS conversations,
  (SELECT count(*) FROM messages)      AS messages,
  (SELECT count(*) FROM jobs)          AS jobs_kept;

ROLLBACK;
