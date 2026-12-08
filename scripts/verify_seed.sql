-- Data-quality checks after running scripts/seed.py. Read-only.
--
-- Run (PowerShell):
--   Get-Content scripts\verify_seed.sql | docker compose exec -T db psql -U jobpilot -d jobpilot

\pset footer off

\echo '== Row counts'
SELECT (SELECT count(*) FROM companies)  AS companies,
       (SELECT count(*) FROM jobs)       AS jobs,
       (SELECT count(*) FROM skills)     AS skills,
       (SELECT count(*) FROM job_skills) AS job_skill_links,
       (SELECT count(*) FROM users)      AS users,
       (SELECT count(*) FROM profiles)   AS profiles;

\echo '== Cleaning rules (every count should be 0)'
SELECT
  (SELECT count(*) FROM jobs WHERE title <> btrim(title) OR title LIKE '%  %')        AS untrimmed_titles,
  (SELECT count(*) FROM companies WHERE name <> initcap(name) AND name = lower(name)) AS lowercase_company_names,
  (SELECT count(*) FROM skills WHERE lower(name) = 'python' AND name <> 'Python')     AS noisy_python_spellings,
  (SELECT count(*) FROM (SELECT lower(name) FROM skills GROUP BY 1 HAVING count(*) > 1) d) AS duplicate_skills,
  (SELECT count(*) FROM jobs WHERE work_mode = 'remote' AND location_city IS NOT NULL) AS remote_jobs_with_city,
  (SELECT count(*) FROM jobs j WHERE NOT EXISTS (SELECT 1 FROM job_skills s WHERE s.job_id = j.id)) AS jobs_without_skills;

\echo '== Most common skills (display names chosen by majority spelling)'
SELECT s.name, count(*) AS jobs
FROM skills s JOIN job_skills js ON js.skill_id = s.id
GROUP BY s.name ORDER BY jobs DESC, s.name LIMIT 8;

\echo '== Annual salary bands in INR (internship stipends were monthly in the CSV)'
SELECT experience_level,
       count(*)                          AS jobs_with_pay,
       round(min(salary_min) / 1e5, 1)   AS min_lpa,
       round(avg(salary_min) / 1e5, 1)   AS avg_min_lpa,
       round(max(salary_max) / 1e5, 1)   AS max_lpa
FROM jobs WHERE salary_currency = 'INR'
GROUP BY experience_level
ORDER BY array_position(ARRAY['internship', 'entry', 'mid', 'senior', 'lead'], experience_level::text);

\echo '== Full-text search preview: "python backend" in Bengaluru, best matches first'
-- OR query + ts_rank: rank grows with each matched term, weighted by where it matched
-- (title = A outranks description = C). An AND query ranked by proximity scores almost
-- everything ~0 here, because the title and description sit far apart in the document.
-- The production ranking is designed in the search service (step c).
SELECT j.id, j.title, c.name AS company, j.work_mode,
       round(ts_rank(j.search_vector, q)::numeric, 3) AS rank
FROM jobs j
JOIN companies c ON c.id = j.company_id,
     to_tsquery('english', 'python | backend') AS q
WHERE j.search_vector @@ q AND lower(j.location_city) = 'bengaluru' AND j.is_active
ORDER BY rank DESC, j.posted_at DESC
LIMIT 5;

\echo '== Demo user profile'
SELECT u.id, u.email, p.years_experience, p.preferred_work_modes, p.skills, p.min_salary, p.salary_currency
FROM users u JOIN profiles p ON p.user_id = u.id
WHERE u.email = 'demo@jobpilot.example';
