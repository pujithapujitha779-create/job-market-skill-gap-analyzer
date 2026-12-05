-- Schema for the Job Market Intelligence and Skill Gap Analyzer
-- Works in SQLite and MySQL 8 (types are ANSI-style).

DROP TABLE IF EXISTS job_skills;
DROP TABLE IF EXISTS job_postings;

CREATE TABLE job_postings (
    job_id           VARCHAR(20)  PRIMARY KEY,
    job_title        VARCHAR(120),
    role             VARCHAR(50),
    company          VARCHAR(120),
    city             VARCHAR(50),
    experience_level VARCHAR(20),
    salary_lpa       DECIMAL(6,2)
);

-- One row per (posting, skill): this is the normalised form of the ';'-separated skills column.
CREATE TABLE job_skills (
    job_id VARCHAR(20),
    skill  VARCHAR(60),
    PRIMARY KEY (job_id, skill)
);

CREATE INDEX idx_postings_role ON job_postings (role);
CREATE INDEX idx_skills_skill  ON job_skills (skill);
