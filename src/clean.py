"""
Data cleaning for raw job postings.

Raw columns expected: job_id, job_title, company, location, experience,
salary_range, skills.

Steps: standardise job titles into role families, normalise skill names,
parse salary ranges to a single LPA (lakhs per annum) value, map experience
text to a level, standardise cities, drop duplicates and unusable rows.
"""

import re

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["job_id", "job_title", "company", "location", "experience", "salary_range", "skills"]

CANONICAL_SKILLS = [
    "Python", "SQL", "Excel", "Power BI", "Tableau", "Statistics", "Machine Learning", "Deep Learning",
    "R", "Java", "Scala", "Spark", "Hadoop", "AWS", "Azure", "GCP", "Docker", "Git", "Airflow", "ETL",
    "Data Warehousing", "MySQL", "PostgreSQL", "MongoDB", "Pandas", "NumPy", "Scikit-learn", "TensorFlow",
    "PyTorch", "NLP", "Data Visualization", "Looker", "DAX", "Power Query", "Communication", "Generative AI",
]
_CANON_LOOKUP = {s.lower(): s for s in CANONICAL_SKILLS}

SKILL_ALIASES = {
    "py": "Python", "python 3": "Python", "python3": "Python",
    "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel", "ms-excel": "Excel",
    "powerbi": "Power BI", "power-bi": "Power BI", "microsoft power bi": "Power BI",
    "ml": "Machine Learning", "dl": "Deep Learning",
    "stats": "Statistics", "statistical analysis": "Statistics",
    "sklearn": "Scikit-learn", "scikit learn": "Scikit-learn", "scikit-learn": "Scikit-learn",
    "postgres": "PostgreSQL", "my sql": "MySQL",
    "genai": "Generative AI", "gen ai": "Generative AI",
    "data visualisation": "Data Visualization", "data viz": "Data Visualization", "visualization": "Data Visualization",
    "amazon web services": "AWS", "google cloud": "GCP", "google cloud platform": "GCP",
    "natural language processing": "NLP", "pyspark": "Spark", "apache spark": "Spark",
    "r programming": "R", "communication skills": "Communication", "tf": "TensorFlow",
}

# Order matters: check more specific patterns first.
ROLE_KEYWORDS = [
    ("Machine Learning Engineer", ["machine learning engineer", "ml engineer", "ai engineer"]),
    ("BI Developer", ["bi developer", "power bi developer", "business intelligence"]),
    ("Business Analyst", ["business analyst"]),
    ("Data Scientist", ["data scientist"]),
    ("Data Engineer", ["data engineer"]),
    ("Data Analyst", ["data analyst", "analytics analyst", "reporting analyst"]),
]

LEVEL_ORDER = ["Fresher", "Junior", "Mid", "Senior"]

CITY_RULES = [
    ("Bengaluru", ["bengaluru", "bangalore"]),
    ("Hyderabad", ["hyderabad", "hyd"]),
    ("Pune", ["pune"]),
    ("Mumbai", ["mumbai"]),
    ("Delhi NCR", ["delhi", "gurgaon", "gurugram", "noida", "ncr", "faridabad", "ghaziabad"]),
    ("Chennai", ["chennai"]),
    ("Kolkata", ["kolkata", "calcutta"]),
    ("Ahmedabad", ["ahmedabad"]),
    ("Remote", ["remote", "work from home", "wfh"]),
]


def normalize_skill(skill):
    """Return the standard name for a skill, or '' if it is unusable."""
    if skill is None or (isinstance(skill, float) and np.isnan(skill)):
        return ""
    s = str(skill).strip()
    if not s or len(s) > 40:
        return ""
    key = re.sub(r"\s+", " ", s.lower())
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    if key in _CANON_LOOKUP:
        return _CANON_LOOKUP[key]
    return s[0].upper() + s[1:]


def normalize_skill_list(text):
    """'ms excel, SQL; python' -> ['Excel', 'SQL', 'Python'] (deduplicated, order kept)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    seen, out = set(), []
    for part in re.split(r"[,;|]", str(text)):
        skill = normalize_skill(part)
        if skill and skill not in seen:
            seen.add(skill)
            out.append(skill)
    return out


def map_role(title):
    """Map a messy job title to a standard role family (None if unknown)."""
    if title is None or (isinstance(title, float) and np.isnan(title)):
        return None
    t = re.sub(r"[^a-z ]", " ", str(title).lower())
    t = re.sub(r"\s+", " ", t)
    for role, keywords in ROLE_KEYWORDS:
        if any(k in t for k in keywords):
            return role
    return None


def parse_salary_lpa(text):
    """'Rs 6.5 - 8.5 LPA' -> 7.5. Returns NaN if missing or implausible."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", str(text))]
    if not nums:
        return np.nan
    value = float(np.mean(nums[:2]))
    return value if 1 <= value <= 100 else np.nan


def parse_experience_level(text):
    """Map experience text to Fresher / Junior / Mid / Senior (None if unknown)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    t = str(text).lower()
    if "fresher" in t or "entry" in t or "intern" in t:
        return "Fresher"
    nums = re.findall(r"\d+(?:\.\d+)?", t)
    if not nums:
        return None
    years = float(nums[0])
    if years < 1:
        return "Fresher"
    if years < 3:
        return "Junior"
    if years < 6:
        return "Mid"
    return "Senior"


def normalize_city(text):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "Other"
    t = str(text).lower()
    for city, keywords in CITY_RULES:
        if any(re.search(rf"\b{re.escape(k)}\b", t) for k in keywords):
            return city
    return "Other"


def clean_postings(raw):
    """Clean a raw postings DataFrame. Returns (clean_df, report_dict)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Raw data is missing columns: {missing}")

    df = raw[REQUIRED_COLUMNS].copy()
    report = {"rows_raw": int(len(df))}

    df["role"] = df["job_title"].map(map_role)
    report["dropped_unknown_role"] = int(df["role"].isna().sum())
    df = df[df["role"].notna()].copy()

    df["skills_list"] = df["skills"].map(normalize_skill_list)
    report["dropped_no_skills"] = int((df["skills_list"].str.len() == 0).sum())
    df = df[df["skills_list"].str.len() > 0].copy()
    df["skills"] = df["skills_list"].map(";".join)
    df = df.drop(columns="skills_list")

    df["salary_lpa"] = df["salary_range"].map(parse_salary_lpa)
    df["experience_level"] = df["experience"].map(parse_experience_level)
    df["city"] = df["location"].map(normalize_city)
    df["company"] = df["company"].astype("string").str.strip()
    df["job_title"] = df["job_title"].astype("string").str.strip()

    before = len(df)
    df = df.drop_duplicates(subset=["job_id"])
    df = df.assign(_t=df["job_title"].str.lower()).drop_duplicates(
        subset=["_t", "company", "city", "skills", "experience_level"]).drop(columns="_t")
    report["dropped_duplicates"] = int(before - len(df))

    report["missing_salary"] = int(df["salary_lpa"].isna().sum())
    report["missing_experience"] = int(df["experience_level"].isna().sum())
    report["rows_clean"] = int(len(df))

    cols = ["job_id", "job_title", "role", "company", "city", "experience_level", "salary_lpa", "skills"]
    return df[cols].reset_index(drop=True), report
