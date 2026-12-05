"""
Analysis functions used by the pipeline, the Streamlit app and the tests.

All functions take the CLEAN postings DataFrame (see clean.py) where `skills`
is a ';'-separated string.
"""

import pandas as pd

from src.clean import LEVEL_ORDER, normalize_skill_list


def explode_skills(df):
    """One row per (posting, skill)."""
    out = df.assign(skill=df["skills"].str.split(";")).explode("skill")
    return out[out["skill"].notna() & (out["skill"] != "")]


def skill_demand(df, top_n=None):
    """Skill, postings, demand_pct (share of postings that ask for the skill)."""
    n = len(df)
    if n == 0:
        return pd.DataFrame(columns=["skill", "postings", "demand_pct"])
    counts = explode_skills(df).groupby("skill")["job_id"].nunique().sort_values(ascending=False)
    out = counts.rename("postings").reset_index()
    out["demand_pct"] = (out["postings"] / n * 100).round(1)
    return out.head(top_n) if top_n else out


def role_skill_demand(df, role, top_n=None):
    return skill_demand(df[df["role"] == role], top_n)


def salary_by_role(df):
    g = df.groupby("role").agg(postings=("job_id", "count"),
                               avg_salary=("salary_lpa", "mean"),
                               median_salary=("salary_lpa", "median")).round(1)
    return g.sort_values("avg_salary", ascending=False).reset_index()


def salary_by_level(df):
    g = df.groupby("experience_level").agg(postings=("job_id", "count"),
                                           avg_salary=("salary_lpa", "mean")).round(1)
    g = g.reindex([l for l in LEVEL_ORDER if l in g.index])
    return g.reset_index()


def jobs_by_city(df):
    g = df.groupby("city").agg(postings=("job_id", "count"), avg_salary=("salary_lpa", "mean")).round(1)
    return g.sort_values("postings", ascending=False).reset_index()


def level_mix(df, role=None):
    d = df if role is None else df[df["role"] == role]
    g = d.groupby("experience_level")["job_id"].count()
    g = g.reindex([l for l in LEVEL_ORDER if l in g.index])
    return g.rename("postings").reset_index()


def skills_by_level(df, level, top_n=8):
    return skill_demand(df[df["experience_level"] == level], top_n)


def skill_gap(df, role, user_skills, top_n=10):
    """
    Compare a user's skills with the market demand for a role.

    Returns a dict:
      postings            number of postings analysed for the role
      table               DataFrame(skill, demand_pct, status) for the role's skills (Have / Missing)
      match_pct           % of the role's top_n skills the user has
      weighted_match_pct  same, but weighted by how often each skill is requested
      have / missing      DataFrames of the top_n skills split by status
      recommendations     missing skills ordered by demand (learn these first)
    """
    demand = role_skill_demand(df, role)
    if demand.empty:
        raise ValueError(f"No postings found for role: {role}")
    mine = {s.lower() for s in normalize_skill_list(",".join(user_skills))}
    demand = demand.copy()
    demand["status"] = demand["skill"].map(lambda s: "Have" if s.lower() in mine else "Missing")

    top = demand.head(top_n)
    have = top[top["status"] == "Have"]
    missing = top[top["status"] == "Missing"]
    weighted = have["demand_pct"].sum() / top["demand_pct"].sum() * 100 if top["demand_pct"].sum() else 0.0
    return {
        "role": role,
        "postings": int((df["role"] == role).sum()),
        "table": demand[["skill", "demand_pct", "status"]],
        "match_pct": round(len(have) / len(top) * 100, 1),
        "weighted_match_pct": round(weighted, 1),
        "have": have[["skill", "demand_pct"]].reset_index(drop=True),
        "missing": missing[["skill", "demand_pct"]].reset_index(drop=True),
        "recommendations": missing["skill"].tolist(),
    }


def kpis(df):
    return {
        "postings": int(len(df)),
        "companies": int(df["company"].nunique()),
        "roles": int(df["role"].nunique()),
        "cities": int(df["city"].nunique()),
        "avg_salary_lpa": round(float(df["salary_lpa"].mean()), 1),
    }
