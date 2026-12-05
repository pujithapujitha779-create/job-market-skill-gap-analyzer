"""
Convert a REAL Kaggle job dataset into this project's raw format.

Supported out of the box: "1.3M LinkedIn Jobs & Skills (2024)" by asaniczka
  https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024
which ships two files:
  linkedin_job_postings.csv   (job_link, job_title, company, job_location, job_level, ...)
  job_skills.csv              (job_link, job_skills)

Usage:
    python -m src.load_real_data --postings linkedin_job_postings.csv \
        --skills job_skills.csv --max-rows 50000
    python -m src.pipeline --raw data/raw/job_postings_real.csv

Column names can differ between dataset versions, so check them against your
download and adjust the COLUMN_MAP below if needed. This dataset has no salary
column, so salary charts will be empty for it; use a dataset with salaries
(e.g. a Kaggle "data science job salaries" dataset) if you need those.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "raw" / "job_postings_real.csv"

COLUMN_MAP = {            # dataset column -> project column
    "job_link": "job_id",
    "job_title": "job_title",
    "company": "company",
    "job_location": "location",
    "job_level": "experience",
}
LEVEL_TO_EXPERIENCE = {"Associate": "1-3 years", "Mid senior": "4-7 years", "Entry level": "Fresher",
                       "Senior": "8-12 years", "Director": "12+ years"}


def convert(postings_path, skills_path, max_rows=None):
    postings = pd.read_csv(postings_path)
    skills = pd.read_csv(skills_path)
    df = postings.merge(skills, on="job_link", how="inner")
    df = df.rename(columns=COLUMN_MAP)
    df["experience"] = df["experience"].map(LEVEL_TO_EXPERIENCE).fillna(df["experience"])
    df["salary_range"] = pd.NA
    df = df.rename(columns={"job_skills": "skills"})
    keep = ["job_id", "job_title", "company", "location", "experience", "salary_range", "skills"]
    df = df[keep]
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--postings", required=True, type=Path)
    ap.add_argument("--skills", required=True, type=Path)
    ap.add_argument("--max-rows", type=int, default=50000)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    out = convert(args.postings, args.skills, args.max_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out):,} rows to {args.out}")
