"""
Generate a SYNTHETIC job-postings dataset so the project runs out of the box.

IMPORTANT: this data is made up. The skill probabilities below are assumptions
chosen for demonstration, NOT real job-market statistics. For real insights,
download a real dataset (see README) and run `python -m src.load_real_data`.

The data is deliberately a little messy (duplicate rows, inconsistent skill
names, mixed salary formats, missing values) so that the cleaning step in
`src/clean.py` has real work to do.

Usage:
    python -m src.generate_sample_data            # 8,000 postings
    python -m src.generate_sample_data --rows 20000
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "raw" / "job_postings_sample.csv"

# Assumed probability that a posting for a role asks for a skill (illustrative only).
ROLE_SKILLS = {
    "Data Analyst": {
        "SQL": .88, "Excel": .85, "Python": .70, "Power BI": .65, "Tableau": .45,
        "Statistics": .55, "Data Visualization": .60, "Pandas": .40, "Communication": .50,
        "Power Query": .20, "DAX": .20, "ETL": .15, "MySQL": .20, "Git": .10, "Generative AI": .10,
    },
    "Business Analyst": {
        "Excel": .85, "SQL": .70, "Power BI": .55, "Tableau": .40, "Communication": .75,
        "Statistics": .30, "Python": .30, "Data Visualization": .40, "Power Query": .15,
    },
    "Data Scientist": {
        "Python": .95, "Machine Learning": .90, "SQL": .70, "Statistics": .75, "Pandas": .60,
        "NumPy": .50, "Scikit-learn": .60, "Deep Learning": .40, "TensorFlow": .25, "PyTorch": .25,
        "NLP": .30, "Git": .30, "AWS": .25, "Generative AI": .25, "R": .20,
    },
    "BI Developer": {
        "Power BI": .80, "SQL": .85, "DAX": .60, "Tableau": .35, "Excel": .55,
        "Data Warehousing": .45, "ETL": .50, "Power Query": .40, "Data Visualization": .55, "Azure": .25,
    },
    "Data Engineer": {
        "Python": .80, "SQL": .90, "Spark": .60, "ETL": .70, "AWS": .50, "Azure": .35, "GCP": .25,
        "Airflow": .40, "Data Warehousing": .50, "Docker": .30, "Git": .40, "Hadoop": .20,
        "Scala": .15, "PostgreSQL": .30, "MongoDB": .15,
    },
    "Machine Learning Engineer": {
        "Python": .95, "Machine Learning": .85, "Deep Learning": .55, "TensorFlow": .40, "PyTorch": .45,
        "Docker": .45, "AWS": .40, "Git": .50, "SQL": .40, "NLP": .35, "Generative AI": .40,
        "Scikit-learn": .40,
    },
}
ROLE_WEIGHTS = {"Data Analyst": .30, "Business Analyst": .20, "Data Scientist": .17,
                "BI Developer": .13, "Data Engineer": .12, "Machine Learning Engineer": .08}
ROLE_TITLES = {
    "Data Analyst": ["Data Analyst"],
    "Business Analyst": ["Business Analyst"],
    "Data Scientist": ["Data Scientist"],
    "BI Developer": ["BI Developer", "Power BI Developer", "Business Intelligence Developer"],
    "Data Engineer": ["Data Engineer"],
    "Machine Learning Engineer": ["Machine Learning Engineer", "ML Engineer"],
}
ROLE_SALARY_MULT = {"Data Analyst": 1.0, "Business Analyst": .95, "Data Scientist": 1.25,
                    "BI Developer": 1.05, "Data Engineer": 1.3, "Machine Learning Engineer": 1.45}

LEVELS = ["Fresher", "Junior", "Mid", "Senior"]
LEVEL_BASE_LPA = {"Fresher": 3.5, "Junior": 6.0, "Mid": 11.0, "Senior": 19.0}
LEVEL_TEXT = {
    "Fresher": ["Fresher", "0-1 years", "0 - 1 yrs"],
    "Junior": ["1-3 years", "2-4 years", "1 - 3 yrs"],
    "Mid": ["3-6 years", "4-7 years", "3 - 5 yrs"],
    "Senior": ["6+ years", "8-12 years", "7 - 10 yrs"],
}
LEVEL_PREFIX = {
    "Fresher": ["", "", "Junior ", "Trainee ", "Associate "],
    "Junior": ["", "", "Associate "],
    "Mid": ["", "", ""],
    "Senior": ["Senior ", "Sr. ", "Lead ", "Senior "],
}
CITIES = {
    "Bengaluru": (.28, 1.15, ["Bengaluru", "Bangalore", "Bengaluru, Karnataka", "bangalore"]),
    "Hyderabad": (.14, 1.05, ["Hyderabad", "Hyderabad, Telangana", "Hyd"]),
    "Pune": (.12, 1.00, ["Pune", "Pune, Maharashtra"]),
    "Mumbai": (.11, 1.10, ["Mumbai", "Mumbai, Maharashtra", "Navi Mumbai"]),
    "Delhi NCR": (.13, 1.08, ["Delhi", "New Delhi", "Gurgaon", "Gurugram", "Noida"]),
    "Chennai": (.08, .97, ["Chennai", "Chennai, Tamil Nadu"]),
    "Kolkata": (.03, .88, ["Kolkata", "Kolkata, West Bengal"]),
    "Ahmedabad": (.02, .85, ["Ahmedabad"]),
    "Remote": (.09, 1.00, ["Remote", "Work from home", "Remote - India"]),
}
# Alternative spellings that the cleaning step must standardise.
SKILL_VARIANTS = {
    "Excel": ["Excel", "MS Excel", "Microsoft Excel", "excel", "Advanced Excel"],
    "Power BI": ["Power BI", "PowerBI", "power bi", "Power-BI"],
    "Python": ["Python", "python", "Python 3", "Py"],
    "SQL": ["SQL", "sql", "Sql"],
    "Machine Learning": ["Machine Learning", "ML", "machine learning"],
    "Deep Learning": ["Deep Learning", "DL"],
    "Statistics": ["Statistics", "Stats", "statistics"],
    "Scikit-learn": ["Scikit-learn", "sklearn", "Scikit Learn"],
    "PostgreSQL": ["PostgreSQL", "Postgres"],
    "Generative AI": ["Generative AI", "GenAI", "Gen AI"],
    "Data Visualization": ["Data Visualization", "Data Visualisation", "Data Viz"],
}
COMPANY_A = ["Nova", "Zenith", "Orbit", "Pixel", "Vertex", "Lumen", "Apex", "Quanta", "Helix", "Nimbus",
             "Cobalt", "Ember", "Sigma", "Atlas", "Pulse", "Vista", "Kite", "Aura", "Delta", "Echo"]
COMPANY_B = ["Technologies", "Solutions", "Labs", "Systems", "Analytics", "Consulting", "Digital", "Data"]


def _salary_text(rng, lpa):
    lo, hi = round(lpa * .85, 1), round(lpa * 1.15, 1)
    return str(rng.choice([f"{lo}-{hi} LPA", f"Rs {lo} - {hi} LPA", f"{lo} to {hi} LPA", f"{lo}-{hi} lakhs"]))


def generate(rows=8000, seed=SEED):
    rng = np.random.default_rng(seed)
    roles = list(ROLE_WEIGHTS)
    role_p = np.array([ROLE_WEIGHTS[r] for r in roles])
    role_p = role_p / role_p.sum()
    city_names = list(CITIES)
    city_p = np.array([CITIES[c][0] for c in city_names])
    city_p = city_p / city_p.sum()
    companies = [f"{a} {b}" for a in COMPANY_A for b in COMPANY_B]

    records = []
    for i in range(rows):
        role = str(rng.choice(roles, p=role_p))
        fresher_boost = .30 if role == "Data Analyst" else .20
        lvl_p = np.array([fresher_boost, .33, .30, .17])
        level = str(rng.choice(LEVELS, p=lvl_p / lvl_p.sum()))
        city = str(rng.choice(city_names, p=city_p))

        title = LEVEL_PREFIX[level][rng.integers(len(LEVEL_PREFIX[level]))] + str(rng.choice(ROLE_TITLES[role]))
        title = str(rng.choice([title, title, title, title.lower(), title.upper()]))

        skills = []
        for skill, p in ROLE_SKILLS[role].items():
            if rng.random() < p:
                skills.append(str(rng.choice(SKILL_VARIANTS.get(skill, [skill]))))
        # small amount of random "noise" skill from other roles
        if rng.random() < .15:
            other = ROLE_SKILLS[str(rng.choice(roles))]
            skills.append(str(rng.choice(list(other))))
        rng.shuffle(skills)

        lpa = LEVEL_BASE_LPA[level] * ROLE_SALARY_MULT[role] * CITIES[city][1] * float(rng.lognormal(0, .15))
        salary = _salary_text(rng, lpa) if rng.random() > .12 else np.nan
        experience = str(rng.choice(LEVEL_TEXT[level])) if rng.random() > .04 else np.nan

        records.append({
            "job_id": f"JOB{i + 1:05d}",
            "job_title": title,
            "company": str(rng.choice(companies)),
            "location": str(rng.choice(CITIES[city][2])),
            "experience": experience,
            "salary_range": salary,
            "skills": ", ".join(skills) if skills and rng.random() > .02 else np.nan,
        })

    df = pd.DataFrame(records)
    # add ~3% exact duplicates (different job_id) to mimic re-posted listings
    dupes = df.sample(frac=.03, random_state=seed).copy()
    dupes["job_id"] = [f"JOB{rows + k + 1:05d}" for k in range(len(dupes))]
    return pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    data = generate(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"Wrote {len(data):,} synthetic postings to {args.out}")
