-- Example analysis queries (run in SQLite or MySQL 8 after `python -m src.pipeline`)

-- 1. Top 15 most demanded skills overall
SELECT skill,
       COUNT(*) AS postings,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM job_postings), 1) AS demand_pct
FROM job_skills
GROUP BY skill
ORDER BY postings DESC
LIMIT 15;

-- 2. Top 10 skills for Data Analyst roles
SELECT s.skill,
       COUNT(*) AS postings,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM job_postings WHERE role = 'Data Analyst'), 1) AS demand_pct
FROM job_skills s
JOIN job_postings p ON p.job_id = s.job_id
WHERE p.role = 'Data Analyst'
GROUP BY s.skill
ORDER BY postings DESC
LIMIT 10;

-- 3. Average salary (LPA) by role
SELECT role,
       COUNT(*) AS postings,
       ROUND(AVG(salary_lpa), 1) AS avg_salary_lpa
FROM job_postings
WHERE salary_lpa IS NOT NULL
GROUP BY role
ORDER BY avg_salary_lpa DESC;

-- 4. Salary by experience level
SELECT experience_level,
       COUNT(*) AS postings,
       ROUND(AVG(salary_lpa), 1) AS avg_salary_lpa
FROM job_postings
WHERE experience_level IS NOT NULL AND salary_lpa IS NOT NULL
GROUP BY experience_level
ORDER BY CASE experience_level
           WHEN 'Fresher' THEN 1 WHEN 'Junior' THEN 2 WHEN 'Mid' THEN 3 ELSE 4 END;

-- 5. Cities with the most openings
SELECT city,
       COUNT(*) AS postings,
       ROUND(AVG(salary_lpa), 1) AS avg_salary_lpa
FROM job_postings
GROUP BY city
ORDER BY postings DESC;

-- 6. Skill gap: a candidate who knows Excel, SQL and Python, targeting Data Analyst
WITH role_demand AS (
    SELECT s.skill,
           ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM job_postings WHERE role = 'Data Analyst'), 1) AS demand_pct
    FROM job_skills s
    JOIN job_postings p ON p.job_id = s.job_id
    WHERE p.role = 'Data Analyst'
    GROUP BY s.skill
)
SELECT skill,
       demand_pct,
       CASE WHEN skill IN ('Excel', 'SQL', 'Python') THEN 'Have' ELSE 'Missing' END AS status
FROM role_demand
ORDER BY demand_pct DESC
LIMIT 10;

-- 7. Top skills asked for in fresher postings
SELECT s.skill,
       COUNT(*) AS postings
FROM job_skills s
JOIN job_postings p ON p.job_id = s.job_id
WHERE p.experience_level = 'Fresher'
GROUP BY s.skill
ORDER BY postings DESC
LIMIT 10;

-- 8. Top 3 skills inside every role (window function)
SELECT role, skill, postings, rnk
FROM (
    SELECT p.role,
           s.skill,
           COUNT(*) AS postings,
           ROW_NUMBER() OVER (PARTITION BY p.role ORDER BY COUNT(*) DESC) AS rnk
    FROM job_skills s
    JOIN job_postings p ON p.job_id = s.job_id
    GROUP BY p.role, s.skill
) ranked
WHERE rnk <= 3
ORDER BY role, rnk;
