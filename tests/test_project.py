import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis as an
from src.clean import (clean_postings, map_role, normalize_city, normalize_skill, normalize_skill_list,
                       parse_experience_level, parse_salary_lpa)
from src.generate_sample_data import generate
from src.pipeline import build_database

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clean_df():
    df, _ = clean_postings(generate(rows=1500))
    return df


def test_normalize_skill_aliases():
    assert normalize_skill("MS Excel") == "Excel"
    assert normalize_skill("powerbi") == "Power BI"
    assert normalize_skill("sklearn") == "Scikit-learn"
    assert normalize_skill("  python ") == "Python"
    assert normalize_skill("") == ""
    assert normalize_skill(np.nan) == ""


def test_normalize_skill_list_dedupes():
    assert normalize_skill_list("ms excel, Excel; python|PYTHON") == ["Excel", "Python"]
    assert normalize_skill_list(np.nan) == []


def test_map_role():
    assert map_role("Sr. Data Analyst") == "Data Analyst"
    assert map_role("POWER BI DEVELOPER") == "BI Developer"
    assert map_role("Business Analyst") == "Business Analyst"
    assert map_role("ML Engineer") == "Machine Learning Engineer"
    assert map_role("Chef") is None


def test_parse_salary():
    assert parse_salary_lpa("Rs 6.0 - 8.0 LPA") == pytest.approx(7.0)
    assert parse_salary_lpa("5 to 7 lakhs") == pytest.approx(6.0)
    assert np.isnan(parse_salary_lpa(np.nan))
    assert np.isnan(parse_salary_lpa("not disclosed"))


def test_parse_experience_and_city():
    assert parse_experience_level("Fresher") == "Fresher"
    assert parse_experience_level("1-3 years") == "Junior"
    assert parse_experience_level("4-7 years") == "Mid"
    assert parse_experience_level("8-12 years") == "Senior"
    assert normalize_city("Bangalore") == "Bengaluru"
    assert normalize_city("Gurgaon") == "Delhi NCR"
    assert normalize_city("Mars") == "Other"


def test_cleaning_removes_duplicates_and_bad_rows():
    raw = generate(rows=500)
    clean, report = clean_postings(raw)
    assert report["rows_clean"] == len(clean) < report["rows_raw"]
    assert clean["job_id"].is_unique
    assert clean["skills"].str.len().min() > 0
    assert set(clean["role"]) <= {"Data Analyst", "Business Analyst", "Data Scientist",
                                  "BI Developer", "Data Engineer", "Machine Learning Engineer"}


def test_skill_demand_percentages(clean_df):
    d = an.role_skill_demand(clean_df, "Data Analyst")
    assert d["demand_pct"].between(0, 100).all()
    assert d.iloc[0]["demand_pct"] >= d.iloc[-1]["demand_pct"]


def test_skill_gap_logic():
    df = pd.DataFrame({
        "job_id": ["1", "2", "3", "4"],
        "role": ["Data Analyst"] * 4,
        "skills": ["SQL;Excel", "SQL;Python", "SQL;Power BI", "SQL;Excel;Power BI"],
    })
    res = an.skill_gap(df, "Data Analyst", ["SQL", "ms excel"], top_n=4)
    status = dict(zip(res["table"]["skill"], res["table"]["status"]))
    assert status["SQL"] == "Have" and status["Excel"] == "Have"
    assert status["Power BI"] == "Missing" and status["Python"] == "Missing"
    assert res["match_pct"] == 50.0                      # 2 of the 4 skills
    assert res["recommendations"][0] == "Power BI"       # most demanded missing skill (2 postings)
    # SQL 100 + Excel 50 have; Power BI 50 + Python 25 missing -> 150 / 225
    assert res["weighted_match_pct"] == pytest.approx(66.7, abs=.1)


def test_skill_gap_unknown_role_raises(clean_df):
    with pytest.raises(ValueError):
        an.skill_gap(clean_df, "Astronaut", ["Python"])


def test_database_and_sql_queries(clean_df, tmp_path):
    db = build_database(clean_df, tmp_path / "t.db", ROOT / "sql" / "schema.sql")
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM job_postings").fetchone()[0] == len(clean_df)
    queries = [q.strip() for q in (ROOT / "sql" / "queries.sql").read_text().split(";\n") if "SELECT" in q]
    assert len(queries) == 8
    for q in queries:
        rows = con.execute(q).fetchall()
        assert rows, f"query returned nothing:\n{q[:80]}"
    con.close()
